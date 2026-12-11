"""Translate benchmark telemetry into service KPI series and trace spans."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from agent_rca import _node_to_service
from experiments.microcearcl.core import number
from experiments.microcearcl.service_io import METRIC_FILES
from experiments.microcearcl.tools.read_exceptions import is_exception
from experiments.microcearcl.tools.read_topology import query as read_placements
from experiments.microcearcl.tools.read_traces import load as read_trace_edges
from experiments.microcearcl.utils.native_data import epoch, logs, services


@dataclass(frozen=True)
class Span:
    id: str
    service: str
    timestamp: float | None = None
    duration: float | None = None  # microseconds
    status: int | None = None
    error: str | None = None
    execution_status: int | None = None
    metadata: dict | None = None

    def raw(self, trace_id):
        return {"trace_id": trace_id, "span_id": self.id, "cmdb_id": self.service,
                "timestamp": self.timestamp, "duration": self.duration, "status_code": self.status,
                "error": self.error, "execution_status": self.execution_status, **(self.metadata or {})}


@dataclass
class Trace:
    id: str
    spans: dict
    edges: list
    source: str
    failed: bool = False

    def trees(self):
        """Use the first observed parent for a join in the original execution DAG."""
        nodes = {key: {"span_id": key, "raw": span.raw(self.id), "children": []}
                 for key, span in self.spans.items()}
        parents = {}
        for parent, child in self.edges:
            if parent not in nodes or child not in nodes or child in parents:
                continue
            ancestor = parent
            while ancestor in parents and ancestor != child:
                ancestor = parents[ancestor]
            if ancestor != child:
                parents[child] = parent
                nodes[parent]["children"].append(nodes[child])
        return [node for key, node in nodes.items() if key not in parents]


def metric_frame(directory):
    """Use service-level KPIs and retain the collector's timestamps in epoch seconds."""
    frames = []
    for name in METRIC_FILES:
        file = directory / name
        if not file.is_file():
            continue
        frame = pd.read_csv(file)
        if "timestamp" not in frame or len(frame.columns) < 2:
            continue
        times = frame.pop("timestamp").map(timestamp_seconds)
        frame = frame.apply(pd.to_numeric, errors="coerce")
        frame = frame.where((frame >= 0) & (frame < float("inf")))
        frame.columns = pd.MultiIndex.from_tuples(
            [tuple(col.split("&", 1)) if "&" in col else (col, Path(name).stem)
             for col in frame.columns], names=["service", "metric"])
        frame.index = pd.Index(times, dtype=float, name="timestamp")
        frames.append(frame.loc[frame.index.notna()].groupby(level=0).mean())
    if not frames:
        return pd.DataFrame()
    metrics = pd.concat(frames, axis=1).sort_index()
    return metrics.loc[:, ~metrics.columns.duplicated()]


def timestamp_seconds(value):
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return epoch(value)
    if not number(value):
        return None
    # Collector files usually use ISO dates. Also accept Unix seconds,
    # milliseconds, microseconds and nanoseconds in converted datasets.
    while abs(value) >= 100_000_000_000:
        value /= 1000
    return float(value)


def mesh_traces(sample, *, span_references=False):
    """Reconstruct span trees from paired caller/callee observations.

    A client span belongs to a preceding server span of the same service only
    when their timings support containment. Missing sides remain missing.
    """
    grouped = defaultdict(list)
    for edge, observations in read_trace_edges(sample)[2].items():
        for stamps, durations, statuses, ref in observations:
            trace_key, call = ref["location"].rsplit("/call/", 1)
            grouped[(Path(ref["file"]).name, trace_key)].append(
                (int(call), edge, stamps, durations, statuses, ref))
    for (name, key), calls in grouped.items():
        spans, edges, inbound = {}, [], defaultdict(list)
        for index, edge, stamps, durations, statuses, ref in sorted(calls, key=lambda item: item[0]):
            client, server = f"{index}:client", f"{index}:server"
            for side, span_id in enumerate((client, server)):
                service, stamp, duration, status = edge[side], stamps[side], durations[side], statuses[side]
                if not service or all(value is None for value in (stamp, duration, status)):
                    continue
                spans[span_id] = Span(span_id, service, stamp / 1e6 if stamp else None, duration,
                                      int(status) if status is not None and 100 <= status <= 599 else None,
                                      metadata={"ref": ref} if span_references else None)
            if client in spans:
                sent = stamps[0]
                enclosing = [entry for entry in inbound[edge[0]] if sent is not None
                             and entry[0] <= sent <= entry[1]]
                if enclosing:
                    edges.append((max(enclosing)[2], client))
                if server in spans:
                    edges.append((client, server))
            if server in spans and stamps[1] is not None and durations[1] is not None:
                inbound[edge[1]].append((stamps[1], stamps[1] + durations[1], server))
        if spans:
            yield Trace(f"{name}/{key}", spans, edges, "mesh")


def execution_service(vertex, record, known):
    names = [record.get("executor"), vertex.split("/", 1)[0]]
    # Some collectors report executor=None for planner/summarizer group spans.
    for name in names:
        if not isinstance(name, str):
            continue
        if name in known:
            return name
        if name.startswith("AgentNetwork") and name.endswith("Group"):
            service = "agent-network-" + name.removeprefix("AgentNetwork").removesuffix("Group").lower()
            if service in known:
                return service
    return next((name for name in names if isinstance(name, str) and name), vertex)


def execution_traces(sample, known, *, span_instances=False):
    """Translate application-level span summaries and their recorded routes."""
    relative = f"{sample.namespace}/graph/call_chains.json"
    rows = sample.json(relative, [])
    for index, row in enumerate(rows if isinstance(rows, list) else []):
        if not isinstance(row, dict):
            continue
        spans, route_edges = {}, []
        instances = defaultdict(list)
        level_positions = {}
        for position, level in enumerate(row.get("levels") or []):
            if not isinstance(level, dict):
                continue
            level_no = level.get("level")
            if isinstance(level_no, (str, int)):
                level_positions.setdefault(level_no, position)
            for edge in level.get("edges") or []:
                if isinstance(edge, dict):
                    route_edges.append((edge.get("source"), edge.get("destination"), position))
            for vertex, record in (level.get("spans") or {}).items():
                if not isinstance(record, dict):
                    continue
                service = execution_service(vertex, record, known)
                duration = record.get("time")
                attempts = [item for item in record.get("attempts") or [] if isinstance(item, dict)]
                error = record.get("error") or next((a["error"] for a in attempts if a.get("error")), None)
                # The collector's application span protocol uses 2/3 for success/failure.
                failed = record.get("status") == 3 or any(a.get("status") == 3 for a in attempts)
                identity = f"{position}:{vertex}" if span_instances else vertex
                metadata = None
                if span_instances:
                    instances[vertex].append((position, identity))
                    metadata = {"task_id": row.get("task_id"), "vertex": vertex, "level": level_no,
                                "attempt_count": len(attempts), "degrade_stage": record.get("degrade_stage"),
                                "ref": {"file": relative, "location": f"/{index}/levels/{position}/spans/{vertex}"}}
                spans[identity] = Span(identity, service, timestamp_seconds(record.get("timestamp")),
                                     float(duration) * 1e6 if number(duration) and duration >= 0 else None,
                                     error=str(error)[:1200] if error else None,
                                     execution_status=3 if failed else record.get("status"), metadata=metadata)
        if spans:
            for edge in row.get("edges") or []:
                if isinstance(edge, dict):
                    route_edges.append((edge.get("source"), edge.get("destination"),
                                        level_positions.get(edge.get("level"))))
            if span_instances:
                edges = list(dict.fromkeys(execution_span_edges(route_edges, instances)))
            else:
                edges = list(dict.fromkeys((a, b) for a, b, _ in route_edges if a in spans and b in spans))
            yield Trace(str(row.get("trace_id") or row.get("task_id") or index), spans, edges,
                        "execution", row.get("task_status") in {3, 8})


def execution_span_edges(routes, instances):
    """Resolve a recorded route against vertex occurrences at its execution level."""
    for source, target, position in routes:
        callers, callees = instances.get(source), instances.get(target)
        if not callers or not callees:
            continue
        if position is None:
            # A flattened edge without level describes only an unambiguous pair.
            if len(callers) == len(callees) == 1:
                yield callers[0][1], callees[0][1]
            continue
        caller = next((span for level, span in reversed(callers) if level <= position), None)
        callee = next((span for level, span in callees if level > position), None)
        if callee is None:
            callee = next((span for level, span in callees if level == position), None)
        if caller and callee and caller != callee:
            yield caller, callee


class Telemetry:
    def __init__(self, sample, *, span_instances=False):
        self.sample = sample
        self.metrics = metric_frame(sample.ns("metrics"))
        normal = sample.normal()
        self.normal = metric_frame(normal.ns("metrics")) if normal else pd.DataFrame()
        known = set(services(sample))
        if len(self.metrics.columns):
            known.update(self.metrics.columns.get_level_values("service"))
        sample.cache["services"] = sorted(known)
        self.traces = [*mesh_traces(sample, span_references=span_instances),
                       *execution_traces(sample, known, span_instances=span_instances)]
        for trace in self.traces:
            known.update(span.service for span in trace.spans.values())
        self.services = sorted(known)
        self.exceptions = exception_logs(sample) if not (sample.metric_trace_only or span_instances) else {}

    def series(self, service, *, normal=False):
        frame = self.normal if normal else self.metrics
        if len(frame.columns) and service in frame.columns.get_level_values("service"):
            return frame[service]
        return pd.DataFrame()

    def service_name(self, candidate):
        """Match exact collector names and unambiguous pod/service aliases."""
        if not isinstance(candidate, str):
            return None
        key = candidate.strip().casefold()
        if not key:
            return None
        base, separator, suffix = key.rpartition("-")
        for name in dict.fromkeys((key, _node_to_service(key), base if separator and suffix.isdigit() else key)):
            exact = [service for service in self.services if service.casefold() == name]
            if len(exact) == 1:
                return exact[0]
            aliases = [service for service in self.services
                       if service.casefold().replace("-", "") == name.replace("-", "")]
            if len(aliases) == 1:
                return aliases[0]
        return None

    def placement_evidence(self, service):
        if self.sample.metric_trace_only:
            return []
        placements = read_placements(self.sample, service=service, limit=8)["placements"]
        result = []
        for row in placements:
            meta = row["node_metadata"]
            zone = meta.get("zone") if isinstance(meta, dict) else meta
            result.append({"node": row["node"], "zone": zone, "first": row["first"], "last": row["last"]})
        return result


def exception_logs(sample):
    """Index timestamped error/warning records for local evidence queries."""
    by_service = defaultdict(list)
    for record in logs(sample):
        text = record["text"]
        warning = any(word.strip("[]:").upper() in {"WARN", "WARNING"} for word in text.split()[:12])
        if is_exception(record) or warning:
            by_service[record["service"]].append(
                {"timestamp": record["timestamp"], "text": text[:1200]})
    return dict(by_service)
