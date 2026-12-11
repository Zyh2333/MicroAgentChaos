"""Phase I — BARO, STRIX and the Consolidation Agent."""
from collections import defaultdict

import networkx as nx
import numpy as np

from experiments.baselines.microcearcl_data import timestamp_seconds

from .bocpd import change_points


def metric_family(metric):
    key = metric.casefold()
    for prefix, fault in (("cpu", "cpu"), ("mem", "memory"), ("fs", "disk"), ("disk", "disk"),
                          ("net", "network"), ("p50", "latency"), ("p90", "latency"), ("p99", "latency"),
                          ("latency", "latency"), ("success_rate", "request_errors")):
        if key.startswith(prefix):
            return fault
    return None


def incident_onset(telemetry, traces):
    """Match the paper's alert input, then infer onset from observed telemetry."""
    alert = telemetry.sample.json("observations/alert.json", {})
    if isinstance(alert, dict):
        for field in ("onset", "timestamp"):
            value = timestamp_seconds(alert.get(field))
            if value is not None:
                return value, "observed_alert"
    values = telemetry.metrics
    selected = [col for col in values if metric_family(col[1]) in ("latency", "request_errors")]
    panel = values[selected] if selected else values
    panel = panel.loc[:, panel.nunique() > 1]
    if len(panel) > 600:
        # Retain coverage across the incident when no alert bounds the input yet.
        panel = panel.groupby(np.arange(len(panel)) * 600 // len(panel), sort=True).median().set_axis(
            panel.index[np.r_[True, np.diff(np.arange(len(panel)) * 600 // len(panel)) != 0]])
    if len(panel) >= 3 and len(panel.columns):
        # Use one latency quantile per service for onset detection. BARO's
        # RobustScorer below still ranks every available metric.
        latency = {}
        keep = []
        for service, metric in panel:
            if metric_family(metric) == "latency" and selected:
                column = (service, metric)
                if service not in latency or metric in ("p90", "latency"):
                    latency[service] = column
            else:
                keep.append((service, metric))
        panel = panel[keep + list(latency.values())].ffill().fillna(0)
        spread = panel.max() - panel.min()
        panel = panel.loc[:, spread > 0]
        if len(panel.columns):
            scaled = (panel - panel.min()) / (panel.max() - panel.min())
            onset = next((point for point in change_points(scaled.to_numpy()) if 0 < point < len(panel)), None)
            if onset is not None:
                return float(panel.index[onset]), "baro_bocpd"
    times = [span.timestamp for trace in traces for span in trace.spans.values()
             if span.timestamp is not None and (span.error or (span.status or 0) >= 400)]
    return (min(times), "first_observed_trace_error") if times else (None, "unobserved")


def metric_ranking(telemetry, onset, pod_metrics):
    """Apply RCAEval's public BARO RobustScaler ranking to real observations."""
    from RCAEval.e2e.baro import baro
    import pandas as pd

    windows = defaultdict(dict)
    for values, normal, entity_key in (
            (telemetry.metrics, telemetry.normal, "service"), (pod_metrics, None, "pod")):
        for column in values:
            entity, metric = column
            service = entity if entity_key == "service" else telemetry.service_name(entity)
            if not service:
                continue
            series = values[column].dropna()
            ref = normal[column].dropna() if normal is not None and column in normal else series.iloc[:0]
            if ref.empty:
                if onset is None:
                    continue
                ref = series[series.index < onset]
            current = series[series.index >= onset] if onset is not None else series
            if ref.empty or current.empty:
                continue
            # BARO ranks increases. An error ratio preserves a fall in success.
            if metric == "success_rate":
                ref, current = 1 - ref, 1 - current
            joined = pd.concat([ref, current], ignore_index=True)
            if joined.nunique() > 1:
                windows[len(ref), len(joined)][service, entity if entity_key == "pod" else None, metric] = joined
    diagnostics = []
    for (split, length), columns in windows.items():
        lookup = {f"column_{index}": column for index, column in enumerate(columns)}
        panel = pd.DataFrame({key: columns[column] for key, column in lookup.items()})
        panel["time"] = range(length)
        scores = baro(panel, inject_time=split, dataset="causalrca-sock-shop", return_scores=True)["scores"]
        for key, score in scores.items():
            if np.isfinite(score):
                service, pod, metric = lookup[key]
                diagnostics.append({"service": service, "pod": pod, "metric": metric,
                                    "fault_hint": metric_family(metric), "score": float(score)})
    return sorted(diagnostics, key=lambda item: (-item["score"], item["service"],
                                                 item["pod"] or "", item["metric"]))


def latency_summary(values):
    if not values:
        return {}
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {"mean_us": float(np.mean(values)), "p50_us": float(p50), "p95_us": float(p95),
            "p99_us": float(p99), "max_us": float(max(values)), "std_us": float(np.std(values)),
            "total_us": float(sum(values))}


def strix(traces):
    """STRIX (§3.1.2) — aggregate dependencies and fuse three ordinal ranks."""
    graph = nx.DiGraph()
    durations, incoming, durations_by_edge = defaultdict(list), defaultdict(list), defaultdict(list)
    for trace in traces:
        for span in trace.spans.values():
            graph.add_node(span.service)
            node = graph.nodes[span.service]
            node["spans"] = node.get("spans", 0) + 1
            failed = bool(span.error or span.execution_status == 3 or (span.status or 0) >= 400)
            node["error_spans"] = node.get("error_spans", 0) + int(failed)
            if span.duration is not None:
                durations[span.service].append(span.duration)
        for start, end in trace.edges:
            source, destination = trace.spans[start], trace.spans[end]
            if source.service == destination.service:
                continue
            edge = source.service, destination.service
            count = graph.edges[edge]["calls"] if graph.has_edge(*edge) else 0
            graph.add_edge(*edge, calls=count + 1)
            refs = graph.edges[edge].setdefault("references", [])
            for span in (source, destination):
                ref = (span.metadata or {}).get("ref")
                if ref and len(refs) < 4 and ref not in refs:
                    refs.append(ref)
            if destination.duration is not None:
                incoming[destination.service].append(destination.duration)
                durations_by_edge[edge].append(destination.duration)
    for edge, values in durations_by_edge.items():
        graph.edges[edge].update(latency_summary(values))
    centrality = nx.pagerank(graph, weight="calls", max_iter=500)
    dimensions = {}
    for service in graph:
        stat = latency_summary(durations[service])
        graph.nodes[service].update(stat)
        tail = latency_summary(incoming[service])
        average = stat.get("mean_us", 0)
        means = [sum(durations[child]) / len(durations[child]) for child in graph.successors(service)
                 if durations[child]]
        downstream = max(means, default=0)
        dimensions[service] = {
            "instability": tail["p99_us"] / tail["p50_us"] if tail.get("p50_us") else None,
            "centrality": centrality[service] * (1 + graph.in_degree(service)) / (1 + graph.out_degree(service)),
            "impact": stat["total_us"] * max(0, 1 - downstream / average) if average else None,
        }
    ranks = defaultdict(dict)
    for axis in ("instability", "centrality", "impact"):
        observed = [(service, values[axis]) for service, values in dimensions.items() if values[axis] is not None]
        last = None
        for index, (service, score) in enumerate(sorted(observed, key=lambda row: (-row[1], row[0])), 1):
            if score != last:
                rank, last = index, score
            ranks[service][axis] = rank
    result = [{"service": service, "rrf_score": sum(1 / (60 + r) for r in ranks[service].values()),
               "metrics": dimensions[service], "metric_ranks": ranks[service]}
              for service in graph]
    return graph, sorted(result, key=lambda item: (-item["rrf_score"], item["service"]))


def valid_confidence(value):
    return type(value) in (int, float) and 0 <= value <= 1


def consolidate(session, telemetry, metric_ranks, trace_ranks, *, reserve, thinking_budget=None):
    """Consolidation Agent (§3.1.3) — fuse asymmetric evidence, retaining provenance."""
    from .context import fit_context

    metrics = [{"service": r["service"], "pod": r["pod"], "metric": r["metric"],
                "fault_hint": r["fault_hint"], "score": r["score"]} for r in metric_ranks]
    context = fit_context({}, {"metric_ranking": metrics, "trace_ranking": trace_ranks}, session.context_budget)
    response = session.ask(
        "hypothesis_fusion",
        'Fuse the BARO metric ranking and STRIX service ranking. Prioritize cross-modal consensus '
        'with the strongest confidence. Infer a plausible fault hint for trace-only candidates where '
        'the metric context supports one. Preserve metrics-only candidates with conservative confidence. '
        'Use scores in [0,1] and observed names. Return '
        '{"ranking":[{"service":"...","fault":"...","confidence":0.0,"provenance":"both|trace|metrics"}]}.',
        context, reserve=reserve, enforce_round_budget=True, thinking_budget=thinking_budget)
    ranking = response.get("ranking")
    inputs = {key: {row["service"] for row in items} for key, items in context.items()}
    hypotheses = {}
    for item in ranking if isinstance(ranking, list) else ():
        if not isinstance(item, dict) or not valid_confidence(item.get("confidence")):
            continue
        service = telemetry.service_name(item.get("service"))
        in_metrics, in_traces = service in inputs["metric_ranking"], service in inputs["trace_ranking"]
        if not (in_metrics or in_traces):
            continue
        available = {"metrics", "trace", "both"} if in_metrics and in_traces else (
            {"metrics"} if in_metrics else {"trace"})
        source = item.get("provenance")
        if not isinstance(source, str) or source not in available:
            source = "both" if in_metrics and in_traces else "metrics" if in_metrics else "trace"
        hypotheses.setdefault(service, {**item, "service": service, "provenance": source})
    return sorted(hypotheses.values(), key=lambda row: -row["confidence"]), response
