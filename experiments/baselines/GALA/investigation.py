"""Phase III — Algorithm 1, running complete one-hop branches concurrently."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import random
from threading import Lock
from time import perf_counter

from .context import fit_context, json_size
from .ranking import valid_confidence


_progress_lock = Lock()


def progress(message):
    with _progress_lock:
        print(f"[GALA+] {message}", flush=True)


@contextmanager
def progress_stage(stage, details=""):
    label = f"{stage} {details}" if details else stage
    started = perf_counter()
    progress(f"{label} started")
    try:
        yield
    except Exception as exc:
        progress(f"{label} error={type(exc).__name__} elapsed={perf_counter() - started:.2f}s")
        raise
    else:
        progress(f"{label} finished elapsed={perf_counter() - started:.2f}s")


class InvestigationMemory:
    def __init__(self, neighbor_rounds):
        self.records = []
        self.neighbor_rounds = neighbor_rounds
        self.lock = Lock()

    def admit_batch(self, size):
        with self.lock:
            if size > self.neighbor_rounds:
                return False
            self.neighbor_rounds -= size
            return True

    def commit(self, record):
        with self.lock:
            self.records.append(record)


def evidence_ids(payload):
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key == "evidence_ids" and isinstance(value, list):
                yield from (item for item in value if isinstance(item, str))
            else:
                yield from evidence_ids(value)
    elif isinstance(payload, list):
        for child in payload:
            yield from evidence_ids(child)


def investigator(session, bundles, service, seed, priors, domain_rules, *, reserve):
    """Assess the local diagnostic bundle against the fused priors."""
    budget = session.context_budget
    # Keep the local prior first when the whole fused ranking will not fit.
    ranking = sorted(priors, key=lambda item: item["service"] != service)
    context = fit_context({"branch": seed}, {"fused_ranking": ranking}, budget // 4)
    context["bundle"] = bundles.bundle(service, max(0, budget - json_size(context) - 32))
    prompt = (
        'You are the Investigator Agent. Reassess the given service from its local diagnostic bundle '
        'and the consolidated ranking. Distinguish symptoms from an originating failure. '
        'Return a JSON object with confidence in [0,1], evidence_summary, causal_reasoning, '
        'supporting_factors and contradicting_factors. Cite observed record IDs in evidence_ids. '
        'Each factor should state the observation and its effect on the hypothesis.')
    if domain_rules:
        prompt += (
            ' Assess possible originating fault domains and types directly from this local evidence. '
            'Use the rules and returned record IDs. Represent each hypothesis in layer_hypotheses '
            'with layer, fault_type, rule_ids, evidence_ids and explanation. Use the exact short layer '
            'ID and the unprefixed fault_type from its registry entry. Indicate missing controls.\n'
            + domain_rules)
    response = session.ask("investigation", prompt, context, reserve=reserve, enforce_round_budget=True,
                           agent={"seed": seed, "service": service})
    ids = set(evidence_ids(response))
    cited = [{**row, "channel": kind} for kind, rows in context["bundle"].items() if isinstance(rows, list)
             for row in rows if row["id"] in ids]
    confidence = response.get("confidence")
    return {"service": service, "seed": seed, "confidence": confidence if valid_confidence(confidence) else None,
            "evidence_summary": response.get("evidence_summary"),
            "causal_reasoning": response.get("causal_reasoning"),
            "supporting_factors": response.get("supporting_factors", []),
            "contradicting_factors": response.get("contradicting_factors", []),
            "layer_hypotheses": response.get("layer_hypotheses", []),
            "evidence_ids": [row["id"] for row in cited], "observations": cited}


def deep_dive(seed, graph, assess, memory, *, threshold, batch_size):
    """Assess the seed, then randomized batches of its direct neighbors."""
    investigated = []

    def examine(service):
        label = f"Phase III investigator seed={seed!r} service={service!r}"
        with progress_stage(label):
            result = assess(service, seed)
            memory.commit(result)
            investigated.append(service)
            progress(f"{label} assessment confidence={result['confidence']} "
                     f"cited_observations={len(result.get('evidence_ids', ()))}")
        return result["confidence"]

    confidence = examine(seed)
    if confidence is not None and confidence >= threshold:
        return {"seed": seed, "investigated": investigated, "stop": "seed_confident"}

    neighbors = sorted(set(graph.predecessors(seed)) | set(graph.successors(seed))) if seed in graph else []
    random.Random(seed).shuffle(neighbors)
    stop = "neighbors_exhausted"
    for start in range(0, len(neighbors), batch_size):
        batch = neighbors[start:start + batch_size]
        if not memory.admit_batch(len(batch)):
            stop = "round_budget"
            break
        progress(f"Phase III neighbor_batch seed={seed!r} batch={start // batch_size + 1} services={batch!r}")
        confidences = [examine(neighbor) for neighbor in batch]
        if any(value is not None and value >= threshold for value in confidences):
            stop = "neighbor_confident"
            break
    return {"seed": seed, "investigated": investigated, "stop": stop}


def investigate(session, bundles, graph, priors, args, domain_rules, *, reserve):
    rounds = max(0, session.max_rounds - session.rounds - reserve)
    seeds = [item["service"] for item in priors[:min(args.gala_branches, rounds)]]
    # Reserving the seed calls ensures a fast branch cannot consume another
    # branch's first assessment. All branches share the remaining capacity.
    memory = InvestigationMemory(rounds - len(seeds))
    progress(f"Phase III plan seeds={seeds!r} mode={'serial' if args.backend == 'replay' else 'parallel'} "
             f"threshold={args.gala_confidence} batch_size={args.gala_neighbor_batch} "
             f"neighbor_rounds={memory.neighbor_rounds}")
    if not seeds:
        return memory.records, []

    def assess(service, seed):
        return investigator(session, bundles, service, seed, priors, domain_rules, reserve=reserve)

    def branch(seed):
        result = deep_dive(seed, graph, assess, memory, threshold=args.gala_confidence,
                           batch_size=args.gala_neighbor_batch)
        progress(f"Phase III branch seed={seed!r} finished investigated={len(result['investigated'])} "
                 f"stop={result['stop']}")
        return result

    if args.backend == "replay":
        branches = list(map(branch, seeds))
    else:
        with ThreadPoolExecutor(max_workers=len(seeds)) as pool:
            branches = list(pool.map(branch, seeds))
    return memory.records, branches
