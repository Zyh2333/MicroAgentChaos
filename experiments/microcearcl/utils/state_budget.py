"""Pack the graph object sent in a round under one serialized-character limit."""
from collections import defaultdict

from experiments.evidence_assoc.view import EVIDENCE_ROLES
from .transcript_budget import size


POLICY = "shared_graph_json_v1"
QUESTIONS_POLICY = "shared_graph_json_v2"
MAX_VISIBLE_GRAPH_QUESTIONS = 3


def _admit(state, edits, limit):
    """Keep a whole display unit, including any records it references, or roll it back."""
    applied = []
    for container, key, value in edits:
        if isinstance(container, list):
            container.append(value)
        elif key not in container:
            container[key] = value
        else:
            continue
        applied.append((container, key))
    if size(state) <= limit:
        return True
    for container, key in reversed(applied):
        if isinstance(container, list):
            container.pop()
        else:
            del container[key]
    return False


def _evidence_units(source, state, rows, records):
    table = state.get("evidence") if "evidence" in source else None
    references = defaultdict(list)
    for original, row in rows:
        for role in EVIDENCE_ROLES:
            for record in original.get(role, ()):
                edit = (row[role], None, record)
                if table is None:
                    yield [edit]
                else:
                    references[record].append(edit)

    groups = source.get("overview", {})
    overview = {group: [] for group in groups}
    for group, entries in groups.items():
        for record in entries:
            edits = [(state, "overview", overview), (overview[group], None, record)]
            if table is not None and "id" in record:
                references[record["id"]].extend(edits)
            else:
                yield edits

    # The contribution view's evidence table already has the M2 ranking.
    for eid in source.get("evidence", {}):
        if (edits := records([eid])) is not None:
            yield [*edits, *references[eid]]


def _record_edits(state, table, evidence, summarize, class_of, ids):
    edits = []
    representatives = ({class_of(eid): eid for eid, row in table.items() if "same_as" not in row}
                       if class_of is not None else {})
    for eid in dict.fromkeys(ids):
        if eid in table:
            continue
        root = class_of(eid) if class_of is not None else eid
        representative = representatives.get(root)
        record = {"same_as": representative} if representative else evidence.get(eid)
        if record is None and summarize is not None and (excerpt := summarize(eid)):
            record = {"summary": excerpt}
        if record is None:
            return None
        edits.extend(((state, "evidence", table), (table, eid, record)))
        representatives.setdefault(root, eid)
    return edits


def _memory_units(memory, state, records):
    if not memory:
        return
    nodes, pairs = {}, []
    view = {**memory, "nodes": nodes, "pairs": pairs}
    attach = (state, "hypotheses", view)

    def references(target, ids):
        for eid in ids:
            edits = records([eid])
            if edits is not None:
                yield [*edits, (target, None, eid)]

    for original in memory["pairs"]:
        added = [key for key in original["ids"] if key not in nodes]
        unique = {key: [] for key in original.get("unique_evidence", {})}
        pair = {**original, "shared_evidence": [], "unique_evidence": unique}
        yield [attach, *((nodes, key, {**memory["nodes"][key], "evidence_ids": []}) for key in added),
               (pairs, None, pair)]
        if not pairs or pairs[-1] is not pair:
            continue
        for key in added:
            yield from references(nodes[key]["evidence_ids"], memory["nodes"][key]["evidence_ids"])
        yield from references(pair["shared_evidence"], original.get("shared_evidence", ()))
        for key, ids in original.get("unique_evidence", {}).items():
            yield from references(unique[key], ids)
    for key, node in memory["nodes"].items():
        if key not in nodes:
            yield [attach, (nodes, key, {**node, "evidence_ids": []})]
            if key in nodes:
                yield from references(nodes[key]["evidence_ids"], node["evidence_ids"])


def _change_units(changes, state, records):
    changes = changes or {}
    new, edges, questions = [], {}, {}
    edge_data = changes.get("edges", {})

    def question_units():
        for qid, question in changes.get("questions", {}).items():
            if len(questions) >= MAX_VISIBLE_GRAPH_QUESTIONS:
                break
            compact = dict(question)
            unique_examples = compact.pop("unique_examples", {})
            edge_id = question.get("edge_id")
            edge = edge_data.get(edge_id)
            ids = list(question["evidence_ids"])
            if edge is not None:
                ids.extend((edge["from"], edge["to"]))
            edits = records(ids)
            if edits is None:
                continue
            if edge is not None:
                edits.extend(((state, "edges", edges), (edges, edge_id, edge)))
            yield [*edits, (state, "questions", questions), (questions, qid, compact)]
            if qid in questions:
                examples = {}
                for rule, eid in unique_examples.items():
                    if (edits := records([eid])) is not None:
                        yield [*edits, (compact, "unique_examples", examples), (examples, rule, eid)]

    def observations():
        for eid in changes.get("observations", ()):
            if (edits := records([eid])) is not None:
                yield [*edits, (state, "new", new), (new, None, eid)]

    def edge_units():
        for eid, edge in edge_data.items():
            if eid not in edges and (edits := records((edge["from"], edge["to"]))) is not None:
                yield [*edits, (state, "edges", edges), (edges, eid, edge)]

    yield from _interleave((question_units(), observations(), edge_units()))


def _interleave(lanes):
    pending = list(lanes)
    while pending:
        for lane in list(pending):
            edits = next(lane, None)
            if edits is None:
                pending.remove(lane)
            else:
                yield edits


def pack_state(source, memory, limit, *, summarize=None, changes=None, class_of=None):
    """Interleave evidence, hypotheses and graph changes under one JSON limit."""
    if limit < 2:
        raise ValueError("--state-budget 至少为 2 个字符，以容纳空 JSON 对象")
    state = {}
    for key in ("records", "round", "state_view", "unassessed_layers", "evidence_bundles"):
        if key in source:
            _admit(state, [(state, key, source[key])], limit)

    # Reserve count widths only. The ledger is updated once, from the final visible IDs.
    counts = dict.fromkeys(("active", "dormant", "archived", "protected", "selected"), source["records"])
    _admit(state, [(state, "activity", counts)], limit)
    _admit(state, [(state, "propositions", [])], limit)
    if ("evidence" in source or changes is not None) and not _admit(
            state, [(state, "evidence", {})], limit):
        return state

    rows = []
    for original in source["propositions"]:
        row = {k: ([] if k in EVIDENCE_ROLES else v) for k, v in original.items()
               if k not in ("graph_reading", "omitted")}
        if "propositions" in state and _admit(state, [(state["propositions"], None, row)], limit):
            rows.append((original, row))

    table = state.get("evidence", {})
    evidence = source.get("evidence", {})

    def records(ids):
        return _record_edits(state, table, evidence, summarize, class_of, ids)

    lanes = [_evidence_units(source, state, rows, records), _memory_units(memory, state, records)]
    if changes is not None:
        lanes.append(_change_units(changes, state, records))
        start = source.get("round", 0) % len(lanes)
        lanes = lanes[start:] + lanes[:start]
    for edits in _interleave(lanes):
        _admit(state, edits, limit)

    for original, row in rows:
        omitted = original.get("omitted", 0) + len(original["support"]) - len(row["support"])
        if omitted:
            _admit(state, [(row, "omitted", omitted)], limit)
        if all(original.get(k) == row.get(k) for k in EVIDENCE_ROLES):
            _admit(state, [(row, "graph_reading", original["graph_reading"])], limit)
    return state


def finish_activity(state, activity, limit):
    """Replace the reserved counters and include as many reactivation events as fit."""
    if "activity" in state:
        counts = state["activity"]
        for key in counts:
            counts[key] = activity[key]
        if _admit(state, [(counts, "reactivated", [])], limit):
            for event in activity["reactivated"]:
                if not _admit(state, [(counts["reactivated"], None, event)], limit):
                    break
        _admit(state, [(counts, "note", activity["note"])], limit)
        if _admit(state, [(counts, "budget_chars", limit), (counts, "spent_chars", limit)], limit):
            # The reported size includes the decimal digits of the field itself.
            while counts["spent_chars"] != size(state):
                counts["spent_chars"] = size(state)
