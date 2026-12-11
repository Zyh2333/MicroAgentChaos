"""Phase II — diagnostic bundles with measured time series, subgraphs and logs."""
from collections import defaultdict
import json
from threading import Lock

import pandas as pd

from experiments.baselines.microcearcl_data import timestamp_seconds
from experiments.microcearcl.core import reference
from experiments.microcearcl.tools import compare_presence, inspect_graph, read_runtime_events
from experiments.microcearcl.tools.read_exceptions import is_exception
from experiments.microcearcl.utils.native_data import logs, services


def json_size(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False))


def fit_context(base, sections, budget):
    """Round-robin fit of whole records. Preserve JSON and each modality."""
    result = {**base, **{key: [] for key in sections}}
    remaining = budget - json_size(result)
    streams = {key: iter(rows) for key, rows in sections.items()}
    while streams and remaining > 0:
        for key, stream in list(streams.items()):
            row = next(stream, None)
            if row is None:
                del streams[key]
                continue
            cost = json_size(row) + int(bool(result[key])) * 2
            if cost <= remaining:
                result[key].append(row)
                remaining -= cost
    return result


def pod_metric_frame(telemetry):
    path = telemetry.sample.ns("metrics/instance.csv")
    if not path.is_file():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if "timestamp" not in frame:
        return pd.DataFrame()
    time = frame.pop("timestamp").map(timestamp_seconds)
    columns = {}
    for name in frame:
        pod, separator, metric = name.partition("_")
        if separator and telemetry.service_name(pod):
            series = pd.to_numeric(frame[name], errors="coerce")
            columns[pod, metric] = series.where((series >= 0) & (series < float("inf")))
    if not columns:
        return pd.DataFrame()
    result = pd.DataFrame(columns).set_axis(pd.Index(time, dtype=float))
    return result.loc[result.index.notna()].groupby(level=0).mean()


def incident_window(frame, onset, window_seconds):
    if onset is None or frame.empty:
        return frame
    return frame.loc[(frame.index >= onset - window_seconds) & (frame.index <= onset + window_seconds)]


def distill_logs(sample, onset, window_seconds):
    """Keep chronological, deduplicated errors and a small normal comparison."""
    buckets = defaultdict(lambda: ([], [], set()))
    for row in logs(sample):
        stamp = row["timestamp"]
        if onset is not None and stamp is not None and abs(stamp - onset) > window_seconds:
            continue
        errors, normal, seen = buckets[row["service"]]
        text = row["text"].split(maxsplit=1)[-1] if stamp is not None else row["text"]
        if not text.strip() or text in seen:
            continue
        error = is_exception(row) or any(
            token.strip("[]:").upper() in {"CRITICAL", "FATAL"} for token in text.split()[:12])
        target = errors if error else normal
        if error or len(normal) < 3:
            target.append({"pod": row["pod"], "timestamp": stamp, "text": text[:800],
                           "is_error": error, "ref": row["ref"]})
            seen.add(text)
    result = {}
    for service, (errors, normal, _) in buckets.items():
        ordered = sorted(errors, key=log_order) + sorted(normal, key=log_order)
        for index, row in enumerate(ordered, 1):
            row["id"] = f"{service}:logs:{index}"
        result[service] = ordered[:len(errors)], ordered[len(errors):]
    return result


def log_order(row):
    return (row["timestamp"] is None, row["timestamp"] or 0)


def select_logs(errors, normal, budget):
    if not errors or json_size(errors) <= budget:
        return fit_context({}, {"logs": errors + normal}, budget)["logs"]
    # Use uniformly spaced errors when the window cannot fit every occurrence.
    average = max(1, json_size(errors) // len(errors))
    count = max(1, min(len(errors), budget // average))
    sample = [errors[i * (len(errors) - 1) // max(1, count - 1)] for i in range(count)]
    return fit_context({}, {"logs": sample}, budget)["logs"]


class DiagnosticBundles:
    def __init__(self, telemetry, graph, traces, pod_metrics, onset, *, domains, window_seconds=600):
        self.telemetry, self.graph = telemetry, graph
        self.sample = telemetry.sample
        self.pod_metrics = incident_window(pod_metrics, onset, window_seconds)
        self.metrics = incident_window(telemetry.metrics, onset, window_seconds)
        self.log_rows = ({} if self.sample.metric_trace_only
                         else distill_logs(self.sample, onset, window_seconds))
        self.domains = domains
        self.span_rows = defaultdict(list)
        self.boundary_pairs = defaultdict(list)
        self.events = defaultdict(list)
        self.known_services = set(services(self.sample))
        self.initialize_traces(traces)
        if domains:
            for item in read_runtime_events.run(self.sample):
                event = item["data"]
                if isinstance(event, dict):
                    endpoints = {telemetry.service_name(event.get(key)) for key in ("source", "target", "service")}
                    for service in endpoints - {None}:
                        observed = {k: v for k, v in event.items() if k in (
                            "kind", "source", "target", "phase", "status", "path", "request_id", "task_id",
                            "timestamp", "source_zone", "target_zone", "error", "message")
                                    and type(v) in (str, int, bool)}
                        self.events[service].append({**observed, "ref": item["ref"]})
        self.cache = {}
        self.lock = Lock()

    def initialize_traces(self, traces):
        for trace in traces:
            for span in trace.spans.values():
                if span.error or span.execution_status == 3 or (span.status or 0) >= 400:
                    self.span_rows[span.service].append(span.raw(trace.id))
            if not self.domains:
                continue
            for parent, child in trace.edges:
                a, b = trace.spans[parent], trace.spans[child]
                task = (b.metadata or {}).get("task_id")
                if (isinstance(task, str) and a.service != b.service
                        and {a.service, b.service} <= self.known_services
                        and (a.error or b.error or a.execution_status == 3 or b.execution_status == 3)):
                    pair = (task, a.service, b.service)
                    self.boundary_pairs[a.service].append(pair)
                    self.boundary_pairs[b.service].append(pair)

    def metric_series(self, service):
        for frame, pod in ((self.pod_metrics, True), (self.metrics, False)):
            for column in frame:
                entity, metric = column
                if (self.telemetry.service_name(entity) if pod else entity) != service:
                    continue
                values = frame[column].dropna()
                if values.empty:
                    continue
                # Keep the observed second bins. Sampling gaps remain gaps.
                points = values.groupby(values.index.astype(int)).mean()
                filename = "instance.csv" if pod else (
                    "latency.csv" if metric in ("p50", "p90", "p99", "latency") else
                    f"{metric}.csv" if metric in ("success_rate", "svc_qps") else "svc_metric.csv")
                ref = reference(f"{self.sample.namespace}/metrics/{filename}", f"{entity}/{metric}")
                yield {"pod": entity if pod else None, "metric": metric,
                       "measurements": {str(stamp): float(value) for stamp, value in points.items()}, "ref": ref}

    def dependency_subgraph(self, service):
        if service not in self.graph:
            return []
        nodes = {service, *self.graph.predecessors(service), *self.graph.successors(service)}
        return [{"caller": start, "callee": end, **data}
                for start, end, data in self.graph.subgraph(nodes).edges(data=True)]

    def domain_rows(self, service):
        result = {"spans": self.span_rows[service][:8], "runtime_events": self.events[service][:8]}
        task = next((row.get("task_id") for row in result["spans"] if row.get("task_id")), None)
        if task:
            details = inspect_graph.query(self.sample, task_id=str(task), limit=12)["spans"]
            result["execution_outputs"] = [
                {"vertex": span["vertex"], "status": span["status"], "error": str(span.get("error"))[:300],
                 "attempts": len(span["attempts"]), "assistant_output_tail": [
                    str(msg.get("content", ""))[-400:] for msg in span.get("messages") or []
                    if isinstance(msg, dict) and msg.get("role") == "assistant"][-2:], "ref": span["ref"]}
                for span in details if service in (span["executor"], span["vertex"].split("/", 1)[0])]
        result["placements"] = self.telemetry.placement_evidence(service)
        pairs = self.boundary_pairs[service]
        if pairs:
            task_id, caller, callee = pairs[0]
            comparisons = compare_presence.query(self.sample, task_id, services=[caller, callee])["services"]
            if comparisons[caller]["count"] and all(row["scanned_files"] for row in comparisons.values()):
                result["boundary"] = [
                    {"identifier": task_id, "caller": caller, "callee": callee,
                     "endpoints": {key: {k: row[k] for k in ("count", "first", "last", "scanned_files")}
                                   for key, row in comparisons.items()},
                     "references": [ref for row in comparisons.values() for ref in row["references"][:2]]}]
        return result

    def bundle(self, service, budget):
        # Share measured bundles across concurrent branches, without sharing the
        # independent Investigator assessments in Algorithm 1.
        with self.lock:
            if service not in self.cache:
                self.cache[service] = {"metrics": list(self.metric_series(service)),
                                       "one_hop_graph": self.dependency_subgraph(service),
                                       **(self.domain_rows(service) if self.domains else {})}
            sections = self.cache[service]
        errors, normal = self.log_rows.get(service, ([], []))
        chosen_logs = select_logs(errors, normal, budget // 3)
        sections = {**sections, "logs": sorted(chosen_logs, key=log_order)}
        numbered = {kind: [{"id": f"{service}:{kind}:{index}", **row} for index, row in enumerate(rows, 1)]
                    for kind, rows in sections.items()}
        # Fit observed metric points as complete JSON entries even for long windows.
        for row in numbered["metrics"]:
            if json_size(row) > budget // 4:
                values = list(row["measurements"].items())
                count = max(1, (budget // 4 - 240) // 30)
                row["measurements"] = dict(values[::max(1, (len(values) + count - 1) // count)])
        return fit_context({"service": service}, numbered, budget)
