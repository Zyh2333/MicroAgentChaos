"""State-driven graph agent.

The ReAct baseline ``CounterfactualAgent`` decides what to read from the transcript.
This agent pushes the evidence graph's semantic state into every round:

* each open proposition carries the records it cites -- content, producer, time
  and relation (same / dependent / single) -- plus independent neighbours;
* the model sees all open propositions at once, advances any layer, and calls
  any available tool;
* constraints live on the result side: bundle-counted support, independent
  controls for refutations, and the query ledger for redundancy;
* Stage-1 submission uses the baseline's checkpoint unchanged: deadline or
  periodic after ``commit_every`` rounds without a commit, regardless of graph
  activity.

The model keeps the part it is uniquely good at: deciding what a record means and
which rule it supports.  Stage 2 keeps the baseline protocol untouched.  The pull
tool ``read_evidence_graph`` belongs to the ReAct ablation.
"""
import hashlib
import json
import time
from collections import defaultdict
from copy import deepcopy

from experiments.evidence_assoc import planner as graph_planner
from experiments.evidence_assoc.hypothesis import HypothesisMemory, proposition_claims
from experiments.evidence_assoc.adapters import claims_from_diagnosis, claims_from_layers, expand_ids
from experiments.evidence_assoc.evolution import (DEFAULT_COMBINATION_SIZE,
                                                   DEFAULT_MAX_COMBINATIONS, ActivityLedger)
from experiments.evidence_assoc.propositions import SUPPORT, assess
from experiments.evidence_assoc.questions import GraphQuestions
from experiments.evidence_assoc.view import EVIDENCE_ROLES, graph_state, summary

from .agent import CounterfactualAgent, _frame
from .graph_verifier import GraphVerifier, Link
from .prompts import (GRAPH_CONTRIBUTION_SYSTEM, GRAPH_QUESTIONS_SECTION, GRAPH_SYSTEM,
                      HYPOTHESIS_SECTION, service_system)
from .registry import DIAGNOSES, SUBMITS, Registry
from .rules import counterfactuals, controls as layer_controls
from .utils import state_budget as graph_budget
from .utils import worklist
from .utils.conversation_log import error_info, timestamp
from .utils.evidence_graph import EvidenceGraphBridge
from .utils import finish_layer_stage
from .utils.finish_diagnosis import ValidationErrors
from .utils.process_response import run as process_response
from .utils.proposition_trace import PropositionTrace
from .utils.context_projection import project_messages
from .utils.transcript_budget import bounded, size as json_size


class CounterfactualGraphAgent(CounterfactualAgent):
    verify_candidate_worklist = True
    workflow_version = "complete_candidates_v2"
    stage_one_candidates = None
    budget_fallback_candidates = None

    def __init__(self, backend, max_rounds=32, max_tool_calls=100, degree_budget=6,
                 commit_every=5, graph_event_sink=None, state_view="semantic",
                 state_budget=12000, project_transcript=False, context_budget=24000,
                 m2_combination_size=DEFAULT_COMBINATION_SIZE,
                 m2_max_combinations=DEFAULT_MAX_COMBINATIONS, m3=False, verify_graph=False,
                 graph_questions=False):
        super().__init__(backend, max_rounds=max_rounds, max_tool_calls=max_tool_calls,
                         commit_every=commit_every, evidence_graph=True,
                         evidence_degree_budget=degree_budget,
                         graph_event_sink=graph_event_sink)
        self.prompt = GRAPH_CONTRIBUTION_SYSTEM if state_view == "contribution" else GRAPH_SYSTEM
        self.m3 = m3
        if graph_questions and not m3:
            raise ValueError("graph_questions 需要 M3")
        self.graph_questions = graph_questions
        self.questions = None
        self.state_budget_policy = graph_budget.QUESTIONS_POLICY if graph_questions else graph_budget.POLICY
        self.verify_graph = verify_graph
        self.verifier = None
        self.proposition_trace = None
        if m3:
            self.prompt += "\n\n" + (GRAPH_QUESTIONS_SECTION if graph_questions else HYPOTHESIS_SECTION)
        self.state_view = state_view
        if state_budget < 2:
            raise ValueError("--state-budget 至少为 2 个字符")
        self.state_budget = state_budget
        self.m2_combination_size = m2_combination_size
        self.m2_max_combinations = m2_max_combinations
        self.project_transcript = project_transcript
        self.context_budget = context_budget

    # ------------------------------------------------------------------ graph
    def _graph(self):
        return self.evidence_graph.associator.graph

    def _strict_candidates(self):
        if self.stage_one_candidates is not None:
            return list(self.stage_one_candidates)
        return super()._strict_candidates()

    def _candidates(self):
        if self.stage_one_candidates is not None:
            return self._strict_candidates()
        return super()._candidates()

    def _checkpoint_instruction(self):
        return ("本轮提交已完成的 R、CF、C 核查。仍不确定的 R/C 写入 unknown_rules；"
                "涉及暂挂层的待验证假设可继续取证或更新。")

    def _stage1_checkpoint(self, round_no):
        if ((self.questions is not None and self.questions.pending())
                or worklist.pending_hypotheses(self)):
            return None
        return super()._stage1_checkpoint(round_no)

    def _resolve(self, identifiers):
        return expand_ids(self._graph(), identifiers or [])

    def _hypothesis_schema(self):
        def entry(description, properties, required):
            return {"type": "object", "description": description, "properties": properties,
                    "required": required, "additionalProperties": False}

        string = {"type": "string"}
        ids = {"type": "array", "items": string}
        draft = {"statement": string, "propositions": ids, "evidence_ids": ids}
        update = entry("更新已有假设，id 引用系统分配的 H 编号。", {
            **draft, "id": string,
            "role": {"type": "string", "enum": ["basis", "confirms", "refutes"]},
        }, ["id", "evidence_ids"])
        if self.graph_questions:
            prediction = {"observable": string, "expectations": {
                "type": "object", "additionalProperties": {
                    "type": "string", "enum": ["present", "absent"]}}}
            answer = entry("根据问题的共有和独有证据包，为两个命题回填可区分的预期。",
                           {"question_id": string, **prediction, "needed_observation": {
                               "type": "object", "description": "预期不同时必填，分别说明两种预期所需的原始观测。",
                               "properties": {"present": string, "absent": string},
                               "additionalProperties": False}},
                           ["question_id", "observable", "expectations"])
            discovery = entry("根据已展示的增量证据提出新假设，系统分配 H 编号。",
                              {"evidence_ids": ids, **prediction},
                              ["evidence_ids", "observable", "expectations"])
            items = [answer, discovery, update]
        else:
            items = [entry("新建假设，系统分配 H 编号。", draft, list(draft)), update]
        return {"type": "array", "items": {"anyOf": items}}

    def _schemas(self, keep=None, stage=None):
        """B2 pushes the semantic state; the pull tool belongs to the B1 ablation."""
        schemas = super()._schemas(keep=keep, stage=stage)
        if self.m3 and self.budget_fallback_candidates is None:
            hypotheses = self._hypothesis_schema()
            for schema in schemas:
                properties = schema["function"]["parameters"]["properties"]
                properties["hypotheses"] = hypotheses
        return [schema for schema in schemas
                if schema["function"]["name"] != "read_evidence_graph"]

    def _state(self, round_no):
        """Semantic digest of the open propositions, pushed every round."""
        graph = self._graph()
        # Parked, excluded and unsupported layers keep their citations in the ledger.
        open_layers = {layer: record for layer, record in self.assessments.items()
                       if (record or {}).get("state") not in
                       worklist.NONBLOCKING_STATES}
        claims, _ = claims_from_layers(open_layers, graph)
        promoted = proposition_claims(graph.hypothesis_memory.proposition_evidence) if self.m3 else []
        claims.extend(c for c in promoted if c.layer not in self.assessments or c.layer in open_layers)
        propositions = assess(graph, claims)
        layers, rules = self.registry.layers, self.registry.rules
        # TODO counterfactuals中的rule id前缀不应该写死
        cf_rules = {layer: list(counterfactuals(layer)) for layer in layers}
        control_rules = {layer: list(layer_controls(layer)) for layer in layers}
        ranked = self.activity.ranked_propositions(
            propositions, rule_text=rules, cf_rules=cf_rules,
            control_rules=control_rules)
        memory_view = {}
        protected = set()
        budget = self.state_budget
        if self.m3 and graph.hypothesis_memory.nodes:
            all_claims, _ = claims_from_layers(self.assessments, graph)
            all_claims = [c for c in all_claims if c.kind != SUPPORT or
                          self.assessments[c.layer].get("state") != "excluded"]
            diagnosis_claims, _ = claims_from_diagnosis(self.final, graph)
            memory_claims = all_claims + diagnosis_claims
            pending_rules = set()
            for node in graph.hypothesis_memory.nodes.values():
                if node["status"] == "pending":
                    pending_rules.update(node["supports"])
                    protected.update(e["id"] for e in node["evidence"])
            for claim in memory_claims + promoted:
                if claim.rule_id in pending_rules:
                    protected.update(claim.evidence_ids)
                    protected.update(claim.control_ids)
            memory_view = graph.hypothesis_memory.view(graph, memory_claims, budget)
        selection = None
        if self.state_view == "contribution":
            selection_started = time.perf_counter()
            selection = self.activity.select(
                ranked, graph, budget=budget,
                hypotheses=({"involved_nodes": protected},) if protected else (),
                combination_size=self.m2_combination_size,
                max_combinations=self.m2_max_combinations)
            selection_seconds = time.perf_counter() - selection_started
        state = graph_state(
            propositions, graph, self.assessments,
            rule_text=rules, layers=layers, round_no=round_no,
            cf_rules=cf_rules, control_rules=control_rules,
            selection=selection, include_ids=True, index_records=self.questions is not None)
        state["state_view"] = self.state_view
        changes = self.questions.view(graph) if self.questions is not None else None
        state = graph_budget.pack_state(
            state, memory_view, budget, summarize=lambda eid: self._evidence_summary(eid, 320),
            changes=changes, class_of=graph.class_of if changes is not None else None)
        if self.questions is not None:
            self.questions.record_shown(state)
        activity = self.activity.refresh(
            state, graph, propositions=ranked, selection=selection, round_no=round_no,
            protected_ids=protected)
        graph_budget.finish_activity(state, activity, budget)
        self.activity.activity_log[-1].update(budget=budget, spent=json_size(state))
        if self.questions is not None:
            view = {"new_ids": state.get("new", []), "edge_ids": list(state.get("edges", {})),
                    "question_ids": list(state.get("questions", {})),
                    "pending_question_ids": self.questions.pending()}
            if any(view.values()):
                preview = {key: ids[:8] for key, ids in view.items()}
                preview["pending_count"] = len(view["pending_question_ids"])
                chars = self.activity.activity_log[-1]["spent"]
                self._log_graph_update("graph_view", "display", {**view, "chars": chars},
                                       preview={**preview, "chars": chars})
        reviews = ([event["submission"] for event in self.verifier.log if event["round"] == round_no - 1]
                   if self.verifier is not None else [])
        if selection is not None:
            self._log_contribution(selection, state, protected, reviews, selection_seconds)
        if self.m3 and graph.hypothesis_memory.nodes:
            self._log_hypothesis_view(memory_view, state, protected, reviews)
        return state

    def _log_contribution(self, selection, state, protected, reviews, elapsed):
        activity = self.activity.activity_log[-1]
        visible_ids = list(state.get("evidence", {}))
        visible_by_rule = {row["rule"]: {role: row[role] for role in EVIDENCE_ROLES if row.get(role)}
                           for row in state.get("propositions", ())}
        event = {"type": "contribution_selection", **activity,
                 "eligible": len(selection.order), "selected": len(selection.active), "rendered": len(visible_ids),
                 "previous_verify_submissions": reviews, "selection_seconds": round(elapsed, 4),
                 "estimated_spent_chars": selection.spent, "rendered_chars": activity["spent"],
                 "score_components": ["dec", "cov", "str", "dis"],
                 "ranking_criteria": ["dec", "cov", "str", "proposition_order", "timestamp", "id"],
                 "costs": selection.costs, "selected_ids": selection.active, "rendered_ids": visible_ids,
                 "by_rule": selection.by_rule, "rendered_by_rule": visible_by_rule,
                 "protected_ids": sorted(protected)}
        self.evidence_graph.record(event, tool="graph_state")
        tests = selection.counterfactual
        top = [(eid, selection.contributions[eid]) for eid in selection.active[:3]]
        print(f"[contribution] round={self.round_no} stage={self.stage} eligible={len(selection.order)} "
              f"selected={len(selection.active)} rendered={len(visible_ids)} "
              f"combos={tests['tested']}/{tests['total']} chars={activity['spent']}/{activity['budget']} "
              f"after_verify={reviews} top={top} elapsed={elapsed:.2f}s", flush=True)

    def _log_hypothesis_view(self, memory_view, state, protected, reviews):
        memory = self._graph().hypothesis_memory
        rendered = state.get("hypotheses", {})
        retained = (self.verifier.withdrawn_hypothesis_references(memory.nodes)
                    if self.verifier is not None else [])
        self.evidence_graph.record({
            "type": "hypothesis_view", "previous_verify_submissions": reviews,
            "statuses": {key: node["status"] for key, node in memory.nodes.items()},
            "positive_pairs": memory_view.get("positive_pairs"),
            "prepared_nodes": memory_view.get("nodes", {}), "rendered_nodes": rendered.get("nodes", {}),
            "prepared_pairs": memory_view.get("pairs", []), "rendered_pairs": rendered.get("pairs", []),
            "protected_ids": sorted(protected), "retained_withdrawn_references": retained,
        }, tool="graph_state")
        print(f"[hypothesis] round={self.round_no} stage={self.stage} view "
              f"nodes={len(memory.nodes)} rendered={len(rendered.get('nodes', {}))} "
              f"pairs={len(rendered.get('pairs', []))} protected={len(protected)} "
              f"retained_withdrawn={len(retained)} after_verify={reviews}", flush=True)

    def _graph_fingerprint(self):
        graph = self._graph()
        return (len(graph.observations), len(graph.edges),
                sum(len(bundles) for bundles in graph.support.values()),
                len(graph.retracted), len(graph.retracted_support), self._memory_revision)

    def _state_signature(self):
        signature = {}
        for layer, record in self.assessments.items():
            if not isinstance(record, dict):
                continue
            signature[layer] = (record.get("state"), record.get("support_state"),
                                tuple(sorted((record.get("cf_states") or {}).items())))
        return signature

    def _delta(self):
        current = self._state_signature()
        changed = {layer: {"state": value[0], "support": value[1], "cf": dict(value[2])}
                   for layer, value in current.items()
                   if self._last_state.get(layer) != value}
        self._last_state = current
        return changed

    # --------------------------------------------------------------- dispatch
    def _record_claim(self, layer):
        """Write or withdraw the layer's E_S edges after a submission."""
        graph = self._graph()
        record = self.assessments.get(layer) or {}
        cited = [entry.get("evidence_id") for entry in record.get("support") or ()
                 if isinstance(entry, dict) and entry.get("evidence_id")]
        if record.get("state") == "excluded":
            # A vetoed layer keeps no E_S edges: its support is withdrawn.
            graph.retract_claim(layer, "layer_excluded")
        elif cited:
            graph.claim(layer, cited)
        elif self.verifier is not None:
            graph.retract_claim(layer, "graph_verify")
        support = graph_planner.layer_support(graph, self.assessments, layer)
        support["sufficient"] = support["corroborated"]
        if self.evidence_graph is not None:
            self.evidence_graph.record({"type": "layer_support", "layer": layer,
                                        "state": record.get("state"), **support})
        return support

    def _prepare_memory(self, payload, assessments=()):
        if not self.m3 or not isinstance(payload, dict):
            return None, [], {}
        updates = payload.get("hypotheses", [])
        if self.questions is None and "hypotheses" not in payload:
            # Capture existing submit_layer.hypothesis without a second model action.
            for item in assessments:
                if not isinstance(item, dict) or not isinstance(item.get("hypothesis"), str):
                    continue
                support = [row for row in item.get("support") or () if isinstance(row, dict)]
                ids, missing = self._resolve([row.get("evidence_id") for row in support])
                rules = [row.get("rule_id") for row in support]
                if ids and not missing and item["hypothesis"].strip() and all(r in self._m3_rules for r in rules):
                    # 假设更新记忆
                    updates.append({"statement": item["hypothesis"], "propositions": rules,
                                    "evidence_ids": ids})
        if updates == []:
            return None, [], {}
        graph = self._graph()
        memory = graph.hypothesis_memory
        if self.questions is None or not isinstance(updates, list):
            nodes, errors = memory.revised(updates, graph, self._m3_rules, self.round_no)
            return nodes, errors, {}
        remaining = list(range(len(updates)))
        errors = []
        while True:
            discards = {}
            nodes, batch_errors = memory.revised(
                [updates[index] for index in remaining], graph, self._m3_rules, self.round_no,
                questions=self.questions, discards=discards)
            for error in batch_errors:
                error["index"] = remaining[error["index"]]
            errors.extend(batch_errors)
            invalid = {error["index"] for error in batch_errors}
            valid = [index for index in remaining if index not in invalid]
            rejected = self._check_question_verdicts(updates, nodes, valid)
            if not rejected:
                return nodes, sorted(errors, key=lambda error: error["index"]), discards
            errors.extend(rejected)
            blocked = {error["index"] for error in rejected}
            remaining = [index for index in valid if index not in blocked]

    def _check_question_verdicts(self, updates, nodes, valid_indices):
        graph = self._graph()
        memory = graph.hypothesis_memory
        by_question = defaultdict(list)
        for index in valid_indices:
            update = updates[index]
            if (update.get("role") not in ("confirms", "refutes")
                    or "question_id" in update or "expectations" in update):
                continue
            hid = update["id"]
            node = nodes[hid]
            origin = node.get("origin") or {}
            if origin.get("question_id") in self.questions.questions and node != memory.nodes.get(hid):
                by_question[origin["question_id"]].append((index, hid, update))
        errors = []
        if not by_question:
            return errors
        current_claims = self._question_claims(memory.proposition_evidence)
        projected = memory.projected_proposition_evidence(nodes.values())
        projected_claims = self._question_claims(projected)
        for qid, verdicts in by_question.items():
            still_needed, after = self.questions.compare(qid, graph, projected_claims)
            if not still_needed:
                continue
            _, before = self.questions.compare(qid, graph, current_claims)
            props = self.questions.questions[qid]["propositions"]
            for index, hid, update in verdicts:
                errors.append({
                    "index": index, "id": hid, "question_id": qid, "outcome": "unknown",
                    "code": "question_still_undistinguished", "propositions": props,
                    "before_bundles": before, "after_bundles": after,
                    "evidence_ids": update["evidence_ids"],
                    "needed_observation": nodes[hid]["origin"].get("needed_observation", ""),
                    "message": f"试算后，{qid} 的命题 {'、'.join(props)} 仍满足出题条件。"
                               "请根据双方共有和独有的证据包继续补查，再提交假设判定。",
                })
        return errors

    def _question_claims(self, proposition_evidence):
        graph = self._graph()
        live = {layer: record for layer, record in self.assessments.items()
                if record.get("state") not in ("excluded", "skipped", "unsupported")}
        claims, _ = claims_from_layers(live, graph)
        for claim in proposition_claims(proposition_evidence):
            if claim.layer not in live and claim.layer in self.assessments:
                continue
            if self.verifier is not None:
                claim.evidence_ids = [eid for eid in claim.evidence_ids
                                      if not self.verifier.blocked(Link(claim.rule_id, claim.kind, eid))]
            claims.append(claim)
        return claims

    def _refresh_questions(self):
        if self.questions is None:
            return
        graph = self._graph()
        claims = self._question_claims(graph.hypothesis_memory.proposition_evidence)
        for qid in self.questions.refresh(graph, claims):
            question = self.questions.questions[qid]
            self._log_graph_update("graph_question", "create", {
                "id": qid, "text": question["text"], "propositions": question["propositions"],
                "evidence_ids": question["evidence_ids"], "bundles": question["bundles"],
                **({"edge_id": question["edge_id"]} if "edge_id" in question else {}),
            })

    def _log_graph_update(self, kind, operation, details, *, preview=None):
        self.evidence_graph.record({"type": kind, "op": operation, **details})
        line = json.dumps(details if preview is None else preview, ensure_ascii=False, separators=(",", ":"))
        print(f"[{kind.replace('_', '-')}] round={self.round_no} stage={self.stage} {operation} {line}",
              flush=True)

    def _commit_memory(self, nodes, *, stage):
        if nodes is None:
            return {}
        graph = self._graph()
        memory = graph.hypothesis_memory
        previous = memory.nodes
        changed = memory.commit(nodes)
        if not changed:
            return {}
        affected_rules = set()
        for key, node in changed.items():
            before = previous.get(key, {})
            old_status = before.get("status")
            known = {(edge["id"], edge["role"]) for edge in before.get("evidence", ())}
            added = [edge for edge in node["evidence"] if (edge["id"], edge["role"]) not in known]
            operation = "revise" if before else "create"
            if node["status"] == "confirmed":
                operation = "contract"
                affected_rules.update(node["supports"])
            elif node["status"] == "refuted" and old_status != "refuted":
                operation = "refute"
            self.evidence_graph.record({"type": "hypothesis", "op": operation, "node": deepcopy(node),
                                        "before_status": old_status, "added_evidence": added,
                                        "added_propositions": [rule for rule in node["supports"]
                                                               if rule not in before.get("supports", {})]})
            origin = node.get("origin")
            context = ""
            if origin:
                fields = {field: origin[field] for field in ("question_id", "edge_id", "expected")
                          if origin.get(field) is not None}
                fields["evidence_ids"] = [edge["id"] for edge in added[:8]]
                if operation in ("create", "revise"):
                    fields["statement"] = node["statement"][:320]
                    if origin.get("needed_observation"):
                        fields["needed_observation"] = origin["needed_observation"][:320]
                context = " " + json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
            print(f"[hypothesis] round={self.round_no} stage={self.stage} {operation} id={key} "
                  f"status={old_status}->{node['status']} propositions={list(node['supports'])} "
                  f"added_evidence={len(added)}{context}", flush=True)
        if self.verifier is not None:
            self.verifier.prune_promoted(trigger="hypothesis_commit")
        edges = {rule: memory.proposition_evidence[rule] for rule in sorted(affected_rules)
                 if rule in memory.proposition_evidence}
        for claim in proposition_claims(edges):
            if claim.kind == SUPPORT:
                graph.claim(claim.rule_id, claim.evidence_ids)
        if affected_rules and self.proposition_trace is not None:
            self.proposition_trace.capture("hypothesis_contraction", self.evidence_graph.tool,
                                           hypotheses=changed.values(), stage=stage)
        self._memory_revision += 1
        return changed

    def _memory_feedback(self, result, nodes, errors, discards, *, stage):
        if not result.get("error") and result.get("committed", True):
            changed = self._commit_memory(nodes, stage=stage)
            if changed:
                result = {**result, "updated_hypotheses": list(changed)}
                if self.questions is not None and (answered := self.questions.record_answers(changed)):
                    result["answered_questions"] = answered
                    for qid in answered:
                        question = self.questions.questions[qid]
                        origins = question["answer"]
                        first = next(iter(origins.values()))
                        predictions = {rule: origin["expected"] for hid, origin in origins.items()
                                       for rule in changed[hid]["supports"]}
                        needed = {origin["expected"]: origin["needed_observation"]
                                  for origin in origins.values()}
                        details = {"id": qid, "observable": first["observable"],
                                   "expectations": predictions, "score": first["score"],
                                   "needed_observation": needed,
                                   "hypothesis_ids": list(origins),
                                   **({"edge_id": question["edge_id"]} if "edge_id" in question else {})}
                        preview = {**details, "observable": first["observable"][:320],
                                   "needed_observation": {key: value[:320] for key, value in needed.items()}}
                        self._log_graph_update("graph_question", "answer", details, preview=preview)
                contracted = {key: list(node["supports"]) for key, node in changed.items()
                              if node["status"] == "confirmed"}
                if contracted:
                    result["contracted_hypotheses"] = contracted
            if discards and (discarded := self.questions.record_discards(discards)):
                result = {**result, "discarded_questions": discarded}
                for qid in discarded:
                    question = self.questions.questions[qid]
                    details = {"id": qid, "reason": "zero_discrimination", **discards[qid],
                               **({"edge_id": question["edge_id"]} if "edge_id" in question else {})}
                    self._log_graph_update("graph_question", "discard", details,
                                           preview={**details, "observable": details["observable"][:320]})
        self._refresh_questions()
        if stage == 1 and ("worklist" in result or self.questions is not None):
            result["worklist"] = worklist.summary(self)
        if errors:
            self.evidence_graph.record({"type": "hypothesis_update", "op": "reject", "errors": errors})
            for error in errors:
                if error.get("code") == "question_still_undistinguished":
                    self._log_graph_update("graph_question", "verify_reject", {
                        "id": error["question_id"], "hypothesis_id": error["id"],
                        "propositions": error["propositions"], "before_bundles": error["before_bundles"],
                        "after_bundles": error["after_bundles"], "evidence_ids": error["evidence_ids"]})
                elif "question_id" in error:
                    self._log_graph_update("graph_question", "reject", {
                        "id": error["question_id"], "reason": error["message"]})
            print(f"[hypothesis] round={self.round_no} stage={self.stage} rejected_updates={len(errors)}",
                  flush=True)
            result = {**result, "hypothesis_errors": errors}
        return result

    def _dispatch(self, name, args, allowed=None):
        if self.budget_fallback_candidates is not None:
            return super()._dispatch(name, args, allowed=DIAGNOSES)
        stage_submit = SUBMITS if self.stage == 1 else DIAGNOSES
        if (self.verifier is None or name not in stage_submit or not isinstance(args, dict)
                or self.final is not None or (allowed is not None and name not in allowed)):
            return self._dispatch_with_memory(name, args, allowed)
        payload = {"assessments": [args]} if self.stage == 1 else args
        try:
            filtered, verification = self._verify_submission(payload, name)
            args = filtered["assessments"][0] if name in SUBMITS else filtered
            result = self._dispatch_with_memory(name, args, allowed)
        finally:
            self.verifier.remember()
        if verification is not None:
            result["graph_verification"] = verification
        return result

    def _verify_submission(self, payload, tool, *, stage=None):
        submitted_stage = self.stage if stage is None else stage
        before = set(self._strict_candidates()) if submitted_stage == 2 else set()
        result = self.verifier.review(payload, stage=stage)
        if result and result["withdrawals"] and self.proposition_trace is not None:
            self.proposition_trace.capture("verify", tool, submission=self.verifier.submissions,
                                           withdrawals=result["withdrawals"])
        lost = before.difference(self._strict_candidates()) if before else set()
        filtered, changes = self.verifier.filter_submission(payload, stage=submitted_stage, lost_candidates=lost)
        if changes:
            self._emit("graph_verification_filter", {"round": self.round_no, "stage": self.stage,
                                                    "submission_stage": submitted_stage,
                                                    "submission": self.verifier.submissions, **changes})
            result = {**(result or {}), **changes}
        return filtered, result

    def _dispatch_with_memory(self, name, args, allowed=None):
        if not self.m3 or not isinstance(args, dict):
            return self._dispatch_graph(name, args, allowed)
        if self.final is not None or (allowed is not None and name not in allowed):
            raise ValueError("当前阶段或检查点不能执行此调用")
        clean_args = {k: v for k, v in args.items() if k != "hypotheses"}
        action_stage = self.stage
        result = self._dispatch_graph(name, clean_args, allowed)
        # A read can merge SAME classes. Validate against the graph after the sync.
        nodes, errors, discards = self._prepare_memory(args, [args] if name == "submit_layer" else ())
        if (name in self.registry.readers or name == "read_evidence") and isinstance(result, dict):
            acquired = self._evidence_ids_of(result)
            prior = result.get("duplicate_of")
            if result.get("redundant"):
                prior = self.ledger.exact.get((name, self.ledger._canonical(clean_args)))
            if prior and not acquired:
                acquired, _ = self._resolve([prior])
            self._graph().hypothesis_memory.record_acquisition(acquired)
        return self._memory_feedback(result, nodes, errors, discards, stage=action_stage)

    def _dispatch_graph(self, name, args, allowed=None):
        if self.evidence_graph is not None:
            self.evidence_graph.begin_tool(name)
        if self.stage == 1 and name in self.registry.readers:
            prior = self.ledger.redundant(name, args)
            if prior:
                self.context_stats["redundant_queries"] += 1
                return {"redundant": True, "already_covered_by": prior,
                        "note": "该查询已被历史查询覆盖；请引用已有 evidence_id，或缩小范围后重试"}
        submitted_stage = self.stage
        result = super()._dispatch(name, args, allowed)
        if name in self.registry.readers:
            evidence_id = result.get("evidence_id") if isinstance(result, dict) else None
            self.ledger.add(name, args, evidence_id)
        if name == "submit_layer" and isinstance(result, dict):
            self._record_cf_errors(args.get("layer"), result)
            support = self._record_claim(args.get("layer"))
            result["graph_support"] = support
            if not support["sufficient"]:
                result["graph_next"] = ("该层的支持只来自一个来源或一条链；"
                                        "需要不同服务/不同执行域的独立记录")
        if name in SUBMITS + DIAGNOSES and self.proposition_trace is not None:
            self.proposition_trace.capture("submit", name, stage=submitted_stage,
                                           submission=self.verifier.submissions if self.verifier else None)
        return result

    def _cf_guard(self, support, entry):
        payload = {"support": support, "cf": [entry]}
        return graph_planner.claim_guard(self._graph(), payload, self._resolve)

    def _record_cf_errors(self, layer, update):
        if self.evidence_graph is not None and update.get("cf_errors"):
            self.evidence_graph.record({"type": "claim_rejected", "layer": layer,
                                        "errors": update["cf_errors"]})

    def _sync_evidence_graph(self, name):
        """Ingest the call's records and feed fresh ids to the activity ledger."""
        super()._sync_evidence_graph(name)
        activity = getattr(self, "activity", None)
        if self.evidence_graph is None or activity is None:
            return
        fresh = getattr(self.evidence_graph, "last_fresh_ids", None)
        if self.questions is not None:
            changes = self.questions.observe(fresh or (), self.evidence_graph.last_edge_changes)
            observations, edges = changes["observations"], changes["edges"]
            if observations or edges:
                counts = {"tool": name, "new_count": len(observations),
                          "added_edges": sum(edge["op"] == "add" for edge in edges),
                          "retracted_edges": sum(edge["op"] == "retract" for edge in edges)}
                self._log_graph_update("graph_delta", "ingest", {**counts, **changes},
                                       preview={**counts, "observations": observations[:8],
                                                "edges": edges[:8]})
                for qid, edge_id in changes["reopened"].items():
                    self._log_graph_update("graph_question", "reopen", {"id": qid, "edge_id": edge_id})
        if fresh:
            activity.on_new_observation(fresh)
            if self.proposition_trace is not None:
                self.proposition_trace.acquire(fresh, name)

    def _evidence_summary(self, evidence_id, limit=160):
        observation = self._graph().observations.get(evidence_id)
        return summary(observation, limit) if observation is not None else None

    @staticmethod
    def _collect_evidence(value):
        found = []

        def walk(item):
            if isinstance(item, dict):
                token = item.get("evidence_id")
                if isinstance(token, str):
                    found.append(token)
                for child in item.values():
                    walk(child)
            elif isinstance(item, list):
                for child in item:
                    walk(child)

        walk(value)
        return found

    def _evidence_ids_of(self, value):
        graph = self._graph()
        ids = []
        for token in self._collect_evidence(value):
            if token in graph.observations and token not in ids:
                ids.append(token)
        return ids

    def _request_messages(self):
        """Full transcript or its bounded projection, plus projection stats."""
        if not self.project_transcript:
            return self.messages, {}
        keep_from = self._round_starts[-2] if len(self._round_starts) >= 2 else 0
        projected, stats = project_messages(
            self.messages, self.activity.states, self._call_evidence,
            summarize=self._evidence_summary, budget=self.context_budget,
            keep_from=keep_from)
        if stats["after_chars"] > self.context_budget:
            current = self._round_starts[-1] if self._round_starts else len(self.messages)
            projected, stats = project_messages(
                self.messages, self.activity.states, self._call_evidence,
                summarize=self._evidence_summary, budget=self.context_budget,
                keep_from=current, max_evidence=2, summary_chars=60)
        return projected, stats

    def _result(self, termination, started):
        value = super()._result(termination, started)
        value["state_log"] = deepcopy(self.state_log)
        value["state_view"] = self.state_view
        value["stalled_rounds"] = self.stalled_rounds
        value["current_state"] = self.last_state
        value["activity_log"] = deepcopy(self.activity.activity_log)
        value["reactivation_log"] = deepcopy(self.activity.reactivation_log)
        value["selection_stats"] = (self.activity.last_selection.summary()
                                    if self.activity.last_selection is not None else None)
        value["projection_stats"] = deepcopy(self.projection_log)
        if self.verifier is not None:
            value["graph_verification"] = deepcopy(self.verifier.log)
        if self.questions is not None:
            value["graph_questions"] = self.questions.snapshot()
        return value

    # ------------------------------------------------------------------- loop
    def diagnose(self, sample, checkpoint=None, event_sink=None):
        self.registry = Registry(sample)
        self.registry.agent = self
        self.assessments, self.verified = {}, set()
        self.stage, self.final = 1, None
        self.stage_one_candidates = None
        self.budget_fallback_candidates = None
        self.history, self.exchanges, self.drafts = [], [], []
        self.last_stage_two = None
        self.observations, self.read_seconds = {}, 0.0
        self.peak_rss_mb = 0.0
        self.pruning_log, self.max_prompt_tokens, self.stage_two_round = [], 0, None
        self._reset_token_stats()
        self.committed, self.stage_one_commits, self.last_commit_round = False, 0, 0
        self.context_stats = {"tool_result_chars": 0, "sent_tool_chars": 0, "truncations": 0,
                              "duplicate_queries": 0, "compacted_results": 0,
                              "submit_checkpoints": 0, "diagnosis_submissions": 0,
                              "evidence_graph_syncs": 0, "evidence_graph_observations": 0,
                              "redundant_queries": 0, "stalled_rounds": 0,
                              "state_changed_rounds": 0,
                              "evidence_edges_retracted": 0,
                              "support_edges_retracted": 0,
                              "active_evidence": 0, "dormant_evidence": 0,
                              "archived_evidence": 0, "reactivated": 0,
                              "projected_messages": 0, "projected_chars": 0}
        self.evidence_graph = EvidenceGraphBridge(
            sample, degree_budget=self.evidence_degree_budget,
            event_sink=self.graph_event_sink,
            context=lambda: (self.round_no, self.stage), capture_changes=self.graph_questions)
        self.questions = GraphQuestions() if self.graph_questions else None
        self.verifier = GraphVerifier(self) if self.verify_graph else None
        self.proposition_trace = PropositionTrace(self)
        self._memory_revision = 0
        if self.m3:
            self._graph().hypothesis_memory = HypothesisMemory()
            self._m3_rules = set(self.registry.rules) | {
                f"{layer}:{kind}" for layer, kinds in self.registry.types.items() for kind in kinds}
        self.ledger = graph_planner.QueryLedger()
        self.activity = ActivityLedger()
        self.projection_log = []
        self._call_evidence = {}
        self._round_starts = []
        self.state_log, self.last_state = [], None
        self.stalled_rounds = 0
        self._last_state = {}
        self._checkpoint_callback, self._event_sink = checkpoint, event_sink
        self.started = time.perf_counter()

        backend_config = (self.backend.configuration() if hasattr(self.backend, "configuration")
                          else {"backend": self.backend.name, "model": self.backend.model})
        allowed_keys = ("backend", "model", "base_url", "timeout_seconds", "max_retries",
                        "request_parameters", "replay_file")
        self.configuration = {**{k: backend_config[k] for k in allowed_keys if k in backend_config},
                              "agent": "graph",
                              "workflow_version": self.workflow_version,
                              "max_rounds": self.max_rounds, "max_tool_calls": self.max_tool_calls,
                              "commit_every": self.commit_every,
                              "state_view": self.state_view,
                              "state_budget": self.state_budget, "state_budget_policy": self.state_budget_policy,
                              "project_transcript": self.project_transcript, "m3": self.m3,
                              "context_budget": self.context_budget}
        if self.graph_questions:
            self.configuration["graph_questions"] = True
        if self.verifier is not None:
            self.configuration["verify_graph"] = True
        if self.state_view == "contribution":
            self.configuration.update(m2_combination_size=self.m2_combination_size,
                                      m2_max_combinations=self.m2_max_combinations)
        service_level = self.registry.service_level
        prompt = (service_system(state_view=self.state_view, m3=self.m3 and not self.graph_questions)
                  if service_level else self.prompt)
        if service_level and self.graph_questions:
            prompt += "\n\n" + GRAPH_QUESTIONS_SECTION
        self._initialize_messages(sample, prompt, "由证据图引导，逐步补足证据并提交两阶段诊断。")
        self._message_hasher = hashlib.sha256()
        for message in self.messages:
            self._message_hasher.update(_frame(message))
        self._emit("session_start", {"configuration": self.configuration,
                                     "messages": self.messages})
        self._save("running")

        calls = 0
        for round_no in range(1, self.max_rounds + 2):
            self.round_no = round_no
            budget_fallback = round_no > self.max_rounds
            if budget_fallback:
                self.budget_fallback_candidates = self._strict_candidates() or worklist.parked(
                    self.assessments, self.registry.layers)
            elif self.stage == 1 and worklist.ready(self):
                transition = finish_layer_stage.run(self, {})
                self.proposition_trace.capture("stage_transition", None, stage=1)
                self.stage_two_round = round_no
                self._emit("stage_transition", {"round": round_no, **transition})
            before_fingerprint = self._graph_fingerprint()
            before_signature = self._state_signature()

            self._round_starts.append(len(self.messages))
            state = self._state(round_no)
            self.last_state = state
            self.state_log.append({"round": round_no, "stage": self.stage, "state": state})
            activity = self.activity.activity_log[-1]
            self.context_stats["active_evidence"] = activity.get("active", 0)
            self.context_stats["dormant_evidence"] = activity.get("dormant", 0)
            self.context_stats["archived_evidence"] = activity.get("archived", 0)
            self.context_stats["reactivated"] = len(self.activity.reactivation_log)
            if budget_fallback:
                candidates = self.budget_fallback_candidates
                tools = self._schemas(keep=DIAGNOSES, stage=2)
                allowed = DIAGNOSES
                notice = {"round": round_no, "stage": self.stage, "phase": "budget_fallback",
                          "rounds_remaining": 0, "candidates": candidates, "graph": state,
                          "next": ("取证轮次已耗尽。请调用 submit_diagnosis，只提交候选服务的 service_order。"
                                   if service_level else
                                   "取证轮次已耗尽。请调用 submit_diagnosis，只提交层级排序 layer_order 和类型排序 diagnoses。"
                                   "每条 diagnoses 填写 layer 和 fault_type。可仅排列已有判断的候选。")}
                if not service_level:
                    notice["fault_types"] = {layer: self.registry.types.get(layer, ()) for layer in candidates}
            elif self.stage == 1:
                checkpoint_reason = self._stage1_checkpoint(round_no)
                if checkpoint_reason:
                    tools = self._schemas(keep=SUBMITS)
                    allowed = SUBMITS
                    self.context_stats["submit_checkpoints"] += 1
                    notice = {"round": round_no, "stage": 1,
                              "submit_checkpoint": checkpoint_reason,
                              "rounds_remaining": self.max_rounds - round_no,
                              "state": self._stage_state(),
                              "graph": state,
                              "next": self._checkpoint_instruction()}
                    self._emit("submit_checkpoint", {"round": round_no, "notice": notice})
                else:
                    tools = self._schemas()
                    allowed = None
                    if not state.get("records"):
                        next_text = ("先读取指标和追踪；之后用 submit_layer 提交已复核的服务。" if service_level
                                     else "先读取日志、指标和执行图；之后用 submit_layer 提交已复核的层。")
                    elif state.get("overview"):
                        next_text = ("尚无层级判断；根据 overview 的已读证据，"
                                     "用 submit_layer 提交已复核的层。")
                    else:
                        next_text = "按 graph 取证；需要时用 submit_layer 提交已复核的层。"
                    notice = {"round": round_no, "stage": 1, "graph": state,
                              "worklist": worklist.summary(self),
                              "delta": self._delta(), "next": next_text}
            else:
                tools = self._schemas()
                allowed = None
                candidates = self._strict_candidates()
                notice = {"round": round_no, "stage": 2,
                          "rounds_remaining": self.max_rounds - round_no,
                          "candidates": candidates,
                          "graph": state,
                          "next": ("证据齐备时一次提交所有候选服务；否则继续取证和更新假设。"
                                   if service_level else
                                   "证据齐备时一次提交所有候选层和类型；否则继续取证和更新假设。")}
                if not service_level:
                    notice["fault_types"] = {layer: self.registry.types[layer] for layer in candidates}
            self._append_message({"role": "user",
                                  "content": json.dumps(notice, ensure_ascii=False)})
            self._emit("state", {"round": round_no, "notice": notice})

            parameters = (self.backend.request_parameters()
                          if hasattr(self.backend, "request_parameters")
                          else {"model": self.backend.model})
            request_messages, projection = self._request_messages()
            request = {**parameters, "message_count": len(request_messages),
                       "messages_sha256": hashlib.sha256(
                           json.dumps(request_messages, ensure_ascii=False).encode()).hexdigest(),
                       "tool_count": len(tools or []),
                       "tools_sha256": hashlib.sha256(
                           json.dumps(tools or [], ensure_ascii=False,
                                      sort_keys=True).encode()).hexdigest()}
            if projection:
                request["projection"] = {key: projection[key] for key in
                                         ("tool_folded", "notices_folded",
                                          "before_chars", "after_chars", "budget")}
                self.projection_log.append({"round": round_no, **projection})
                self.context_stats["projected_messages"] += (
                    projection["tool_folded"] + projection["notices_folded"])
                self.context_stats["projected_chars"] = projection["after_chars"]
            exchange = {"round": round_no, "stage": self.stage, "started_at": timestamp(),
                        "configuration": deepcopy(self.configuration), "request": request,
                        "status": "pending"}
            turn = {"round": round_no, "stage": self.stage, "summary": "", "tool_calls": []}
            if budget_fallback:
                exchange["phase"] = turn["phase"] = "budget_fallback"
            self.exchanges.append(exchange)
            self.history.append(turn)
            self._emit("llm_request", exchange)
            self._save("running")
            try:
                message, metadata = self.backend.complete(request_messages, tools)
            except Exception as exc:
                exchange.update(status="backend_error", error=error_info(exc),
                                finished_at=timestamp())
                turn["error"] = type(exc).__name__
                self._emit("llm_error", {"round": round_no, "error": exchange["error"]})
                return self._finish("round_budget_exhausted" if budget_fallback else "backend_error")
            exchange.update(status="response_received",
                            response={"message": deepcopy(message),
                                      "metadata": deepcopy(metadata)},
                            finished_at=timestamp())
            turn.update(metadata)
            turn["assistant_message"] = deepcopy(message)
            usage = metadata.get("usage") or {}
            self._record_completion_usage(metadata)
            self._emit("llm_response", {"round": round_no, **exchange["response"]})
            if metadata.get("finish_reason") == "length" and not (message.get("tool_calls") or []):
                self.context_stats["truncations"] += 1
                exchange["status"] = "response_truncated"
                self._append_message(deepcopy(message))
                turn["summary"] = message.get("content") or ""
                feedback = {"role": "user", "content": json.dumps({
                    "error": "输出被 max_completion_tokens 截断，未解析任何判断。",
                    "next": "本轮只提交一个层的增量 delta，或先调用一个工具。",
                    "rounds_remaining": self.max_rounds - round_no}, ensure_ascii=False)}
                self._append_message(feedback)
                self._emit("response_truncated", {"round": round_no, "usage": usage,
                                                  "message": feedback})
                self._save("running")
                continue
            if not self._valid_message(message):
                exchange["status"] = "invalid_assistant_message"
                turn["error"] = "invalid_assistant_message"
                feedback = {"role": "user",
                            "content": "返回格式无效，请使用规范的 function tool_calls 或阶段 JSON。"}
                self._append_message(feedback)
                self._emit("feedback", {"round": round_no, "message": feedback})
                self._save("running")
                continue
            self._append_message(deepcopy(message))
            turn["summary"] = message.get("content") or ""
            self._save("running")
            tool_calls = message.get("tool_calls") or []
            if budget_fallback and not tool_calls:
                exchange["status"] = "missing_submit_diagnosis"
                break
            if not tool_calls:
                parsed = None
                verify_submission = False
                verification = None
                try:
                    content = (message.get("content") or "").strip()
                    if content.startswith("```json") and content.endswith("```"):
                        content = content[7:-3].strip()
                    parsed = json.loads(content)
                    verify_submission = (self.verifier is not None and isinstance(parsed, dict)
                                         and isinstance(parsed.get("assessments" if self.stage == 1
                                                                   else self.registry.order_field), list))
                    if verify_submission:
                        parsed, verification = self._verify_submission(parsed, "stage_json")
                    if self.stage == 2 and isinstance(parsed, dict) and isinstance(
                            parsed.get(self.registry.order_field), list):
                        self.last_stage_two = deepcopy(parsed)
                    submitted_stage = self.stage
                    assessments = parsed.get("assessments", ()) if isinstance(parsed, dict) else ()
                    self.evidence_graph.begin_tool("stage_json")
                    memory_only = (self.questions is not None and isinstance(parsed, dict)
                                   and parsed.keys() == {"hypotheses"})
                    update = {} if memory_only else process_response(self, parsed)
                    if submitted_stage == 1 and not memory_only:
                        for assessment in update["assessments"]:
                            if not assessment.get("ignored"):
                                self._record_cf_errors(assessment["layer"], assessment)
                                self._record_claim(assessment["layer"])
                        self.stage_one_commits += 1
                        self.last_commit_round = round_no
                    nodes, errors, discards = self._prepare_memory(parsed, assessments or ())
                    self.proposition_trace.capture("submit", "stage_json", stage=submitted_stage,
                                                   submission=self.verifier.submissions if verify_submission else None)
                    if self.m3:
                        update = self._memory_feedback(update, nodes, errors, discards, stage=submitted_stage)
                    if not memory_only:
                        self.committed = True
                except ValidationErrors as exc:
                    update = {"errors": exc.errors,
                              "next": "按 error.code 逐项修复后重新提交；不要只改格式。"}
                    if self.stage == 2:
                        self.drafts.append({"round": round_no, "stage": self.stage,
                                            "payload": parsed, "errors": exc.errors})
                except (ValueError, TypeError, KeyError) as exc:
                    update = {"error": str(exc),
                              "next": "继续查询观测，或按当前阶段的 JSON 格式提交判断。"}
                    if self.stage == 2 and isinstance(parsed, dict):
                        self.drafts.append({"round": round_no, "stage": self.stage,
                                            "payload": parsed,
                                            "errors": [{"code": type(exc).__name__,
                                                        "message": str(exc)}]})
                finally:
                    if verify_submission:
                        self.verifier.remember()
                if isinstance(update, dict):
                    if verification is not None:
                        update["graph_verification"] = verification
                    update.setdefault("rounds_remaining", self.max_rounds - round_no)
                    update.setdefault("stage", self.stage)
                    pruning = update.get("pruning")
                    if pruning:
                        event = {"round": round_no, **pruning}
                        self.pruning_log.append(event)
                        self._emit("prune", event)
                    if update.get("worklist"):
                        self._emit("worklist_update", {"round": round_no, **update["worklist"]})
                    transition = update.get("transition")
                    if transition:
                        self.stage_two_round = round_no
                        self._emit("stage_transition", {"round": round_no, **transition})
                turn["workflow"] = update
                feedback = {"role": "user", "content": json.dumps(update, ensure_ascii=False)}
                self._append_message(feedback)
                self._emit("workflow", {"round": round_no, "update": update,
                                        "message": feedback})
                self._save("running")
            for call in tool_calls:
                if calls >= self.max_tool_calls and not budget_fallback:
                    return self._finish("tool_budget_exhausted")
                calls += 1
                function = call.get("function") or {}
                name = function.get("name", "")
                entry = {"id": call["id"], "name": name,
                         "arguments_raw": function.get("arguments"), "arguments": None,
                         "status": "running"}
                turn["tool_calls"].append(entry)
                self._emit("tool_call", {"round": round_no, "call": call})
                self._save("running")
                try:
                    args = json.loads(function.get("arguments", "{}"))
                    entry["arguments"] = args
                    self.proposition_trace.call_id = call["id"]
                    output = self._dispatch(name, args, allowed=allowed)
                    entry["status"] = "completed"
                except (ValueError, TypeError, KeyError) as exc:
                    output = {"error": str(exc)}
                    entry.update(status="error", error_type=type(exc).__name__)
                except Exception as exc:
                    output = {"error": type(exc).__name__,
                              "note": "数据工具失败；此结果不支持排除"}
                    entry.update(status="error", error_type=type(exc).__name__)
                finally:
                    self.proposition_trace.call_id = None
                entry["result"] = output
                if name in self.registry.readers:
                    self._call_evidence[call["id"]] = self._evidence_ids_of(output)
                original = json_size(output)
                if isinstance(output, dict) and output.get("duplicate_of"):
                    self.context_stats["duplicate_queries"] += 1
                    view = output
                else:
                    view = bounded(output)
                    sent = json_size(view)
                    self.context_stats["tool_result_chars"] += original
                    self.context_stats["sent_tool_chars"] += sent
                    if sent < original:
                        self.context_stats["compacted_results"] += 1
                        self._emit("transcript_compacted", {
                            "round": round_no, "call_id": call["id"], "name": name,
                            "original_chars": original, "sent_chars": sent})
                tool_message = {"role": "tool", "tool_call_id": call["id"],
                                "content": json.dumps(view, ensure_ascii=False,
                                                      allow_nan=False)}
                self._append_message(tool_message)
                self._emit("tool_result", {"round": round_no, "call_id": call["id"],
                                           "result": output, "message": tool_message,
                                           "status": entry["status"]})
            exchange["status"] = "processed"
            moved = (self._graph_fingerprint() != before_fingerprint
                     or self._state_signature() != before_signature)
            turn["state_changed"] = moved
            self.context_stats["state_changed_rounds"] += int(moved)
            if moved:
                self.stalled_rounds = 0
            else:
                self.stalled_rounds += 1
                self.context_stats["stalled_rounds"] += 1
            self.context_stats["evidence_edges_retracted"] = len(self._graph().retracted)
            self.context_stats["support_edges_retracted"] = len(self._graph().retracted_support)
            self._emit("round_end", {"round": round_no, "stage": self.stage,
                                     "candidates": self._candidates()})
            if budget_fallback:
                self.proposition_trace.capture("budget_diagnosis", "submit_diagnosis")
                self._emit("budget_diagnosis", {"round": round_no, "stage": self.stage,
                                              "status": "processed" if self.final else "no_ranking",
                                              "diagnosis": self.final})
            self._save("completed" if self.final else "running")
            if self.final is not None:
                return self._finish("completed")
        return self._finish("round_budget_exhausted")
