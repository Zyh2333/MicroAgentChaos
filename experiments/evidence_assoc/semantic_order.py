"""Online comparison scores for independent evidence in the semantic view."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import cache
from itertools import combinations, product
from random import Random

from .compat import contextual, semantic
from .extract import shared_refs


_EXECUTION_KEYS = {"traceid", "taskid", "requestid"}
_MAX_REFERENCE_RECORDS_PER_KIND = 64
_MIN_REFERENCE_PAIRS = 20


def _execution_ids(observation):
    return {(key.replace("_", ""), value) for key, value in observation.features.identifiers
            if key.replace("_", "") in _EXECUTION_KEYS}


def independent_display_score(graph):
    """Return a scorer for a graph with an online observation corpus."""
    corpus = graph.corpus
    span = graph.corpus_span or corpus.time_scale

    def time_group(gap):
        return None if gap is None else gap > span

    @cache
    def reference_records():
        by_kind = defaultdict(dict)
        for obs in sorted(graph.observations.values(), key=lambda obs: obs.id):
            ids = _execution_ids(obs)
            if ids and obs.features.tokens:
                by_kind[obs.kind].setdefault(obs.identity_key, (obs, ids, {key for key, _ in ids}))
        return {kind: Random(0).sample(list(records.values()),
                                      min(len(records), _MAX_REFERENCE_RECORDS_PER_KIND))
                for kind, records in by_kind.items()}

    @cache
    def background(kinds):
        groups = defaultdict(dict)
        left, right = (reference_records().get(kind, ()) for kind in kinds)
        pairs = combinations(left, 2) if kinds[0] == kinds[1] else product(left, right)
        for (a, a_ids, a_keys), (b, b_ids, b_keys) in pairs:
            if a_ids & b_ids or not (a_keys & b_keys) or shared_refs(a, b):
                continue
            gap = contextual(a, b, corpus).detail.get("gap_seconds")
            pair = tuple(sorted((a.id, b.id)))
            groups[time_group(gap)][pair] = semantic(a, b, corpus).value
        return {group: (scores, sorted(scores.values())) for group, scores in groups.items()}

    @cache
    def pair_score(pair, confidence):
        edge = graph.edges[("independent", *pair)]
        dims = edge.detail.get("dimensions", {})
        values = [value for name in ("structural", "contextual")
                  if (value := dims.get(name, {}).get("value")) is not None]
        a, b = (graph.observations[key] for key in pair)
        kinds = tuple(sorted((a.kind, b.kind)))
        gap = dims.get("contextual", {}).get("gap_seconds")
        scores, ordered = background(kinds).get(time_group(gap), ({}, ()))
        in_reference = pair in scores
        count = len(ordered) - in_reference
        if count >= _MIN_REFERENCE_PAIRS:
            value = semantic(a, b, corpus).value
            if value is not None:
                # Ties get their midrank. Leave the target pair out of the comparison.
                less = bisect_left(ordered, value)
                at_most = bisect_right(ordered, value)
                values.append((less + at_most - in_reference) / (2 * count))
        return 1.0 - sum(values) / len(values) if values else confidence

    return lambda left, right, confidence: pair_score(tuple(sorted((left, right))), confidence)
