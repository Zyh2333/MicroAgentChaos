"""Track graph changes and ask about proposition pairs with overlapping evidence."""
from collections import defaultdict
from copy import deepcopy
from itertools import combinations
from math import comb

from .propositions import SUPPORT


def _needs_question(shared, left, right):
    return bool(shared) and 2 * shared >= min(left, right)


def _bundle_comparison(pair, counts, shared):
    unique = {rule: counts[rule] - shared for rule in pair}
    union = shared + sum(unique.values())
    return {"shared": shared, "unique": unique, "overlap": round(shared / union, 3) if union else 0.0}


class GraphQuestions:
    def __init__(self):
        self.observations = {}
        self.edges = {}
        self.questions = {}
        self.shown_observations = set()
        self.shown_edges = set()
        self.shown_questions = set()
        self.visible_question_ids = ()
        self._edge_ids = {}
        self._support_evidence = {}

    def observe(self, evidence_ids, edges):
        fresh = [eid for eid in evidence_ids if eid not in self.observations]
        self.observations.update(dict.fromkeys(fresh))
        changed, reopened = [], {}
        for event in edges:
            relation, left, right = event["relation"], event["a"], event["b"]
            if relation == "SAME":
                left, right = sorted((left, right))
            key = relation, left, right
            eid = self._edge_ids.setdefault(key, f"E{len(self._edge_ids) + 1:04d}")
            edge = {"from": left, "to": right, "relation": relation}
            if event["op"] == "retract":
                edge["retracted"] = True
            if edge != self.edges.get(eid):
                self.edges[eid] = edge
                self.shown_edges.discard(eid)
                changed.append({"id": eid, "op": event["op"], **edge})
                for qid, question in self.questions.items():
                    if question.get("edge_id") == eid and "discarded" not in question:
                        if question.pop("answer", None) is not None:
                            reopened[qid] = eid
                        question["revision"] = question.get("revision", 0) + 1
                        self.shown_questions.discard(qid)
        return {"observations": fresh, "edges": changed, "reopened": reopened}

    def refresh(self, graph, claims):
        """Refresh one question per pair using both propositions' full bundle sets."""
        anchors = defaultdict(set)
        bundles = defaultdict(dict)
        self._support_evidence = defaultdict(set)
        for claim in claims:
            if claim.kind != SUPPORT:
                continue
            for eid in claim.evidence_ids:
                if eid in graph.observations:
                    bundle = graph.bundle_of(eid)
                    anchors[bundle].add(claim.rule_id)
                    bundles[claim.rule_id].setdefault(bundle, eid)
                    self._support_evidence[claim.rule_id].add(eid)
        shared_bundles = defaultdict(set)
        for bundle, propositions in anchors.items():
            for pair in combinations(sorted(propositions), 2):
                shared_bundles[pair].add(bundle)
        # A low overall overlap can still leave the smaller side entirely dependent on shared evidence.
        overlaps = {(left, right): shared for (left, right), shared in shared_bundles.items()
                    if _needs_question(len(shared), len(bundles[left]), len(bundles[right]))}
        known = {tuple(q["propositions"]): qid for qid, q in self.questions.items()}
        for pair, qid in known.items():
            self.questions[qid]["inactive"] = pair not in overlaps
        if not overlaps:
            return []

        bundle_edges = {}
        for edge_id, edge in self.edges.items():
            if not edge.get("retracted"):
                bundle_edges[graph.bundle_of(edge["from"])] = edge_id

        created = []
        for pair, shared in sorted(overlaps.items()):
            n_shared = len(shared)
            qid = known.get(pair)
            if qid is None:
                qid = f"Q{len(self.questions) + 1:04d}"
                self.questions[qid] = {
                    "text": "哪项可补查的观测能区分这两个命题？",
                    "propositions": list(pair),
                }
                created.append(qid)
            question = self.questions[qid]
            if "answer" in question or "discarded" in question:
                continue
            question["bundles"] = _bundle_comparison(pair, {rule: len(bundles[rule]) for rule in pair},
                                                     n_shared)
            example = min(shared, key=lambda bundle: (bundle not in bundle_edges, bundle))
            question["evidence_ids"] = list(dict.fromkeys(bundles[rule][example] for rule in pair))
            unique_examples = {}
            for rule in pair:
                if exclusive := bundles[rule].keys() - shared:
                    unique_examples[rule] = bundles[rule][min(exclusive)]
            if unique_examples:
                question["unique_examples"] = unique_examples
            else:
                question.pop("unique_examples", None)
            if example in bundle_edges:
                question["edge_id"] = bundle_edges[example]
            else:
                question.pop("edge_id", None)
        return created

    def compare(self, qid, graph, claims):
        """Evaluate the original pair without the display or question-ID deduplication state."""
        pair = self.questions[qid]["propositions"]
        bundles = {rule: set() for rule in pair}
        for claim in claims:
            if claim.kind == SUPPORT and claim.rule_id in bundles:
                bundles[claim.rule_id].update(graph.bundle_of(eid) for eid in claim.evidence_ids
                                              if eid in graph.observations)
        left, right = pair
        shared = len(bundles[left] & bundles[right])
        counts = {rule: len(bundles[rule]) for rule in pair}
        return _needs_question(shared, counts[left], counts[right]), _bundle_comparison(pair, counts, shared)

    def pending(self):
        return [qid for qid, q in self.questions.items()
                if "answer" not in q and "discarded" not in q and not q.get("inactive")]

    def view(self, graph):
        shown = {graph.class_of(eid) for eid in self.shown_observations}
        representatives = {}
        for eid in self.observations:
            if graph.class_of(eid) not in shown:
                representatives.setdefault(graph.bundle_of(eid), eid)

        def priority(qid):
            stats = self.questions[qid]["bundles"]
            return (qid in self.shown_questions, min(stats["unique"].values()), -stats["overlap"])

        pending = sorted(self.pending(), key=priority)
        referenced_edges = {self.questions[qid].get("edge_id") for qid in pending}
        return {
            "observations": list(representatives.values()),
            "edges": {eid: edge for eid, edge in self.edges.items()
                      if eid not in self.shown_edges or eid in referenced_edges},
            "questions": {
                qid: {key: value for key, value in self.questions[qid].items()
                      if key not in ("revision", "inactive")}
                for qid in pending
            },
        }

    def record_shown(self, state):
        self.shown_observations.update(state.get("evidence", {}))
        self.shown_edges.update(state.get("edges", {}))
        self.visible_question_ids = tuple(state.get("questions", {}))
        self.shown_questions.update(self.visible_question_ids)

    def hypotheses(self, update, graph, allowed_rules):
        """Prepare hypothesis drafts or a discard for a valid zero-score answer."""
        qid = update.get("question_id")
        revision = None
        edge_id = None
        if update.get("role", "basis") != "basis":
            raise ValueError("新假设使用 basis")
        observable = update.get("observable")
        if not isinstance(observable, str) or not observable.strip():
            raise ValueError("observable 须说明待核查的具体观测")
        observable = observable.strip()
        expectations = update.get("expectations")
        if (not isinstance(expectations, dict) or not expectations
                or any(not isinstance(rule, str) or rule not in allowed_rules
                       for rule in expectations)
                or any(value not in ("present", "absent") for value in expectations.values())):
            raise ValueError("expectations 须为命题 ID 到 present 或 absent 的映射")

        if qid is not None:
            question = self.questions.get(qid) if isinstance(qid, str) else None
            if question is None or qid not in self.shown_questions:
                raise ValueError("question_id 须引用已展示的问题")
            if "answer" in question:
                raise ValueError(f"{qid} 已回填")
            if "discarded" in question:
                raise ValueError(f"{qid} 已舍弃")
            if question.get("inactive"):
                raise ValueError(f"{qid} 当前证据包重叠已降低，无需回填")
            if set(expectations) != set(question["propositions"]):
                raise ValueError(f"{qid} 需要为每个列出的命题回填预期")
            sources = question["evidence_ids"]
            revision = question.get("revision", 0)
            edge_id = question.get("edge_id")
        else:
            sources = update.get("evidence_ids")
            if (not isinstance(sources, list) or not sources
                    or not all(isinstance(eid, str) and eid in graph.observations for eid in sources)
                    or not any(eid in self.observations and eid in self.shown_observations for eid in sources)):
                raise ValueError("新假设须引用已展示的问题或已展示的增量证据 ID")

        predicted_present = sum(value == "present" for value in expectations.values())
        pairs = comb(len(expectations), 2)
        discrimination = (predicted_present * (len(expectations) - predicted_present) / pairs
                          if pairs else 0.0)
        if qid is not None and discrimination == 0:
            return [], {"observable": observable, "expectations": dict(expectations),
                        "score": discrimination, "revision": revision}
        required_observations = update.get("needed_observation", {})
        outcomes = set(expectations.values())
        if (not isinstance(required_observations, dict)
                or any(outcome not in outcomes or not isinstance(text, str) or not text.strip()
                       for outcome, text in required_observations.items())):
            raise ValueError("needed_observation 须为预期到待查观测说明的映射")
        if qid is not None and required_observations.keys() != outcomes:
            raise ValueError("预期不同时，needed_observation 须分别说明 present 和 absent 需要补查什么")
        baseline = set(sources)
        if qid is not None:
            for rule in expectations:
                baseline.update(self._support_evidence.get(rule, ()))
        by_outcome = defaultdict(list)
        for rule, expected in sorted(expectations.items()):
            by_outcome[expected].append(rule)
        drafts = [
            {"statement": f"{'、'.join(rules)}：预期「{observable}」{'出现' if expected == 'present' else '未出现'}",
             "propositions": rules, "evidence_ids": sources,
             "origin": {"question_id": qid, "observable": observable, "expected": expected,
                        "needed_observation": required_observations.get(expected, observable).strip(),
                        "score": discrimination, "evidence_ids": sources, "revision": revision,
                        **({"baseline_evidence_ids": sorted(baseline), "bundles": question["bundles"]}
                           if qid is not None else {}),
                        **({"edge_id": edge_id} if edge_id else {})}}
            for expected, rules in by_outcome.items()
        ]
        return drafts, None

    def record_discards(self, discards):
        discarded = []
        for qid, response in discards.items():
            question = self.questions[qid]
            if ("answer" not in question and "discarded" not in question
                    and response["revision"] == question.get("revision", 0)):
                question["discarded"] = response
                discarded.append(qid)
        return discarded

    def record_answers(self, changed):
        answers = defaultdict(dict)
        covered = defaultdict(set)
        for hid, node in changed.items():
            origin = node.get("origin") or {}
            qid = origin.get("question_id")
            question = self.questions.get(qid)
            if (question is not None and "answer" not in question and "discarded" not in question
                    and origin.get("revision") == question.get("revision", 0)):
                answers[qid][hid] = origin
                covered[qid].update(node["supports"])
        completed = []
        for qid, origins in answers.items():
            if covered[qid] == set(self.questions[qid]["propositions"]):
                self.questions[qid]["answer"] = origins
                completed.append(qid)
        return completed

    def snapshot(self):
        return deepcopy({"edges": self.edges, "questions": self.questions})
