"""Explain the accepted proposition evidence and its changes during diagnosis."""
import json
from collections import defaultdict

from ..graph_verifier import CF_ROLES, DIAGNOSIS_ROLES, HYPOTHESIS_ROLES, LAYER_ROLES
from ..rules import type_signature


class PropositionTrace:
    def __init__(self, agent):
        self.agent = agent
        self.call_id = None
        self.acquired = {}
        self.edges = {}
        self.states = {}
        self.trace = defaultdict(list)
        self.hypothesis_reasons = defaultdict(dict)
        self.sequence = 0

    def _route(self, action, tool, **fields):
        return {"round": self.agent.round_no, "stage": self.agent.stage, "action": action,
                "tool": tool, **({"call_id": self.call_id} if self.call_id is not None else {}), **fields}

    def acquire(self, ids, tool):
        for eid in ids:
            self.acquired.setdefault(eid, self._route("observe", tool))

    def _snapshot(self):
        edges, states = {}, {}

        def add(rule, role, ids, source, reason=None, reason_source=None, hypothesis_role=None, *,
                ledger_only=False):
            if not isinstance(ids, (list, tuple)):
                return
            for eid in ids:
                fact = self.agent.registry.evidence.get(eid) if isinstance(eid, str) else None
                if not fact or fact.get("kind") != "raw_observation":
                    continue
                key = (rule, role, eid, source, hypothesis_role or "")
                edge = {"role": role, "evidence_id": eid, "source": source,
                        "reason": reason or None, "reason_source": reason_source if reason else None}
                if ledger_only:
                    edge["ledger_only"] = True
                if hypothesis_role:
                    edge["hypothesis_role"] = hypothesis_role
                    edge["hypotheses"] = self.hypothesis_reasons.get(key, {})
                edges[key] = edge

        for layer, record in self.agent.assessments.items():
            states[layer] = record["state"]
            explanation = record.get("explanation")
            for field, role in LAYER_ROLES.items():
                for entry in record.get(field, ()):
                    note = entry.get("note")
                    add(entry["rule_id"], role, [entry["evidence_id"]], "layer_assessment",
                        note or explanation, "evidence_note" if note else "layer_explanation",
                        ledger_only=role == "support" and record["state"] == "excluded")
            for entry in record.get("cf", ()):
                rule = entry["rule_id"]
                states[rule] = entry["state"]
                for field, role in CF_ROLES.items():
                    add(rule, role, entry.get(field, ()), "layer_assessment",
                        entry.get("explanation"), "cf_explanation")
            add(layer, "support_coverage", record.get("support_coverage_ids", ()), "layer_assessment",
                explanation, "layer_explanation")
        memory = self.agent._graph().hypothesis_memory
        if memory is not None:
            for rule, roles in memory.proposition_evidence.items():
                for role, ids in roles.items():
                    add(rule, HYPOTHESIS_ROLES[role], ids, "hypothesis_contraction", hypothesis_role=role)
        for entry in (self.agent.final or {}).get("diagnoses", ()):
            rule = f"{entry['layer']}:{entry['fault_type']}"
            for field, role in DIAGNOSIS_ROLES.items():
                add(rule, role, entry.get(field, ()), "diagnosis", entry.get("explanation"), "diagnosis_explanation")
        return edges, states

    def _record(self, proposition, operation, route, **details):
        self.sequence += 1
        self.trace[proposition].append({"sequence": self.sequence, "operation": operation,
                                        "route": route, **details})

    def capture(self, action, tool, *, hypotheses=(), withdrawals=(), **route_fields):
        route = self._route(action, tool, **route_fields)
        for node in hypotheses:
            if node["status"] != "confirmed":
                continue
            for rule in node["supports"]:
                for evidence in node["evidence"]:
                    role = evidence["role"]
                    key = (rule, HYPOTHESIS_ROLES[role], evidence["id"], "hypothesis_contraction", role)
                    self.hypothesis_reasons[key][node["id"]] = node["statement"]
        edges, states = self._snapshot()
        graph = self.agent._graph()
        blocked = {(w["proposition"], w["role"], graph.class_of(w["evidence_id"])): w for w in withdrawals}
        for link in withdrawals:
            self._record(link["proposition"], "block", route,
                         **{key: value for key, value in link.items() if key != "proposition"})
        for key in sorted(self.edges.keys() - edges.keys()):
            rule, role, eid, _, _ = key
            witness = blocked.get((rule, role, graph.class_of(eid))) if blocked else None
            self._record(rule, "remove", route, edge=self.edges[key],
                         **({"reason": witness["reason"],
                             "conflict_evidence_ids": witness["conflict_evidence_ids"]} if witness else {}))
        for key, edge in sorted(edges.items()):
            prior = self.edges.get(key)
            if edge.get("hypotheses"):
                statements = edge["hypotheses"]
                edge["hypotheses"] = dict(statements)
                edge["reason"] = "\n".join(dict.fromkeys(statements.values()))
                edge["reason_source"] = "hypothesis_statement"
            if prior is None:
                edge["added_via"] = route
                self._record(key[0], "add", route, edge=edge)
            else:
                edge["added_via"] = prior["added_via"]
                if edge != prior:
                    self._record(key[0], "update", route, before=prior, edge=edge)
        for rule, state in sorted(states.items()):
            previous = self.states.get(rule)
            if state != previous:
                self._record(rule, "state", route, before=previous, after=state)
        self.edges, self.states = edges, states

    def _evidence(self, eid):
        fact = self.agent.registry.evidence[eid]
        record = {key: fact[key] for key in ("tool", "stage", "text", "references") if key in fact}
        if eid in self.acquired:
            record["acquired_via"] = self.acquired[eid]
        text = record.get("text", "").lstrip()
        if text.startswith("{"):
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                return record
            attempts = data.get("attempts")
            if isinstance(attempts, list):
                routes = [
                    {key: attempt[key] for key in ("service_target", "degrade_stage", "status") if key in attempt}
                    for attempt in attempts if isinstance(attempt, dict) and attempt.get("service_target")
                ]
                if routes:
                    record["execution_routes"] = routes
        return record

    def document(self, termination):
        if (self.agent.final or {}).get("salvaged"):
            self.capture("salvage_diagnosis", None)
        diagnosis = self.agent.final or {}
        registry = self.agent.registry
        propositions = {layer: {"layer": layer,
                                "explanation": self.agent.assessments.get(layer, {}).get("explanation")}
                        for layer in registry.layers}
        propositions.update({key: {"layer": row["layer"], "definition": row["description"]}
                             for key, row in registry.rules.items()})
        for layer, kinds in registry.types.items():
            for kind in kinds:
                signature = type_signature(layer, kind) or {}
                propositions[f"{layer}:{kind}"] = {"layer": layer, "definition": signature.get("description")}
        visible = defaultdict(list)
        for key, edge in sorted(self.edges.items()):
            visible[key[0]].append(edge)
        confirmed = {f"{row['layer']}:{row['fault_type']}" for row in diagnosis.get("diagnoses", ())}
        for rule, proposition in propositions.items():
            proposition["state"] = self.states.get(rule)
            proposition["layer_state"] = self.states.get(proposition["layer"])
            proposition["in_final_diagnosis"] = rule in confirmed
            proposition["evidence"] = visible.get(rule, [])
        evidence_ids = {edge["evidence_id"] for edge in self.edges.values()}
        for entries in self.trace.values():
            for event in entries:
                evidence_ids.update(event.get("conflict_evidence_ids", ()))
                edge = event.get("edge", event)
                if "evidence_id" in edge:
                    evidence_ids.add(edge["evidence_id"])
        return {"schema_version": 1,
                "final": {"termination": termination, "stage": self.agent.stage,
                          "order": diagnosis.get(registry.order_field, []),
                          "fault_order": diagnosis.get("fault_order", []), "propositions": propositions},
                "trace": dict(sorted(self.trace.items())),
                "evidence": {eid: self._evidence(eid) for eid in sorted(evidence_ids)}}
