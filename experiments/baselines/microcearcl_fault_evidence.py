"""Collect layer-relevant observations from native telemetry for external baselines."""
from collections import defaultdict
from itertools import islice, zip_longest
import json
from pathlib import Path
import re

from experiments.microcearcl.core import number, reference
from experiments.microcearcl.rules import LAYERS
from experiments.microcearcl.tools import analyze_latency, compare_presence, read_runtime_events, read_traces
from experiments.microcearcl.utils.native_data import logs, services

from .microcearcl_data import execution_service


# These patterns retrieve observations for review. A matching line alone does
# not establish the origin of a failure or a fault type.
LOG_TERMS = {
    "F0": r"zone_degrade|cross[_ -]?zone|crossserviceunavailable",
    "F1": r"\b(?:503|504)\b|service[_ -]unavailable|connection (?:reset|refused)|timed? ?out|readiness",
    "F2": r"\b(?:401|429)\b|invalid[_ -]api[_ -]key|insufficient[_ -]quota|rate[_ -]limit",
    "F3": (r"missing required arguments|task[_ -]?id.{0,24}(?:empty|missing|none|null|为空|缺失)"
           r"|(?:empty|missing).{0,24}(?:task[_ -]?id|subtaskid|flowid)"
           r"|(?:response|request) (?:stage|phase)|task[_ -]?id[\"']?\s*[:=]\s*[\"']{2}"),
    "F4": (r"truncat|unexpected end|unterminated|jsondecodeerror|invalid json|failed to parse"
           r"|replay(?:ed)?|duplicate (?:response|execution|tool call)|repeat(?:ed)? (?:response|execution|tool call)"),
}
PATTERNS = {layer: re.compile(pattern, re.IGNORECASE) for layer, pattern in LOG_TERMS.items()}
MODEL_CONTEXT = re.compile(r"\b(?:llm|model|openai|chatgpt)\b|chat.completions|chatcompletion", re.I)
TARGET_PHASE = re.compile(r"\b(?:target|callee|server)[_ -]|execut(?:ed|ion)|response[_ -]sent", re.I)
RUNTIME_FIELDS = ("kind", "timestamp", "source", "target", "source_zone", "target_zone", "status", "phase",
                  "reporter", "service", "endpoint", "path", "request_id", "task_id", "trace_id", "error", "message",
                  "duration_ms", "original_length", "received_length", "finish_reason", "attempt")


def json_size(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False))


def small(value):
    if isinstance(value, str):
        return value[:480]
    if value is None or isinstance(value, bool) or number(value):
        return value
    if isinstance(value, list):
        return [small(item) for item in value[:4]]
    return None


class Evidence:
    def __init__(self):
        self.groups = {layer: defaultdict(list) for layer in LAYERS}

    def add(self, layer, channel, data, refs=(), *, key=None):
        if layer not in self.groups:
            return
        records = self.groups[layer][channel]
        key = key if key is not None else json.dumps(data, ensure_ascii=False, sort_keys=True)
        if len(records) < 8 and all(previous != key for previous, _ in records):
            records.append((key, {"channel": channel, "observed": data, "references": list(refs)[:4]}))

    def bounded(self, budget):
        """Interleave channels and give each configured layer its own context quota."""
        result = {layer: [] for layer in LAYERS}
        if not result:
            return result
        quota = max(0, (budget - json_size(result)) // len(result))
        for layer, channels in self.groups.items():
            remaining = quota
            for column in zip_longest(*channels.values()):
                for item in filter(None, column):
                    _, record = item
                    row = {"id": f"{layer}-{len(result[layer]) + 1}", **record}
                    cost = json_size(row) + 2
                    if cost <= remaining:
                        result[layer].append(row)
                        remaining -= cost
        return result


def excerpt(text, match):
    start = max(0, match.start() - 210)
    return text[start:start + 480]


def collect_logs(sample, evidence):
    for row in logs(sample):
        text = row["text"]
        for layer, pattern in PATTERNS.items():
            if layer not in evidence.groups or len(evidence.groups[layer]["service_log"]) >= 8:
                continue
            match = pattern.search(text)
            if match:
                if layer == "F2" and match[0] in ("401", "429") and not MODEL_CONTEXT.search(text):
                    continue
                message = excerpt(text, match)
                content = (message.split(maxsplit=1)[-1]
                           if row["timestamp"] is not None and message == text[:480] else message)
                evidence.add(layer, "service_log", {"service": row["service"],
                             "timestamp": row["timestamp"], "message": message}, [row["ref"]],
                             key=(row["service"], content))


def runtime_observations(telemetry, evidence):
    comparisons = []
    requests = defaultdict(list)
    for row in read_runtime_events.run(telemetry.sample):
        event = row["data"]
        if not isinstance(event, dict):
            continue
        data = {key: small(event[key]) for key in RUNTIME_FIELDS if key in event}
        description = " ".join(str(data.get(key, "")) for key in
                               ("kind", "status", "phase", "endpoint", "path", "error", "message", "finish_reason"))
        layers = {layer for layer, pattern in PATTERNS.items() if pattern.search(description)}
        if data.get("source_zone") and data.get("target_zone"):
            layers.add("F0")
        if str(data.get("kind", "")).casefold() in {"model_call", "model_response"}:
            layers.add("F2")
        if data.get("original_length") is not None and data.get("received_length") is not None:
            layers.add("F4")
        for layer in layers:
            evidence.add(layer, "runtime_event", data, [row["ref"]])
        caller, callee = (telemetry.service_name(event.get(side)) for side in ("source", "target"))
        request_id = event.get("request_id")
        task_id = event.get("task_id")
        if isinstance(request_id, str) and request_id:
            requests[request_id].append((data, row["ref"]))
        identifier = request_id or task_id
        if isinstance(identifier, str) and identifier and caller and callee and caller != callee:
            if "F1" in layers or "F3" in layers:
                comparisons.append((identifier, caller, callee, row["ref"]))
    # Use the same request identifier for both ends. A caller timeout alone is
    # a symptom; a separate execution/response record can locate the boundary.
    for identifier, items in requests.items():
        phases = {str(data.get("phase")).casefold() for data, _ in items if data.get("phase")}
        endpoints = {(data.get("source"), data.get("target")) for data, _ in items
                     if isinstance(data.get("source"), str) and isinstance(data.get("target"), str)}
        if len(phases) < 2 or len(endpoints) != 1 or not any(TARGET_PHASE.search(phase) for phase in phases):
            continue
        data = {"request_id": identifier, "stages": [item for item, _ in items[:4]]}
        refs = [ref for _, ref in items[:4]]
        for layer in ("F1", "F3"):
            evidence.add(layer, "boundary", data, refs)
    return comparisons


def execution_observations(telemetry, evidence):
    sample = telemetry.sample
    file = f"{sample.namespace}/graph/call_chains.json"
    rows = sample.json(file, [])
    comparisons = []
    tasks = {}
    catalog = set(telemetry.services)
    for index, graph in enumerate(rows if isinstance(rows, list) else []):
        if not isinstance(graph, dict):
            continue
        task = graph.get("task_id") or graph.get("trace_id")
        if isinstance(task, str) and Path(task).name == task and task not in (".", ".."):
            tasks[task] = graph.get("task_status") in {3, 8}
        predecessors = defaultdict(set)
        for edge in graph.get("edges") or []:
            if isinstance(edge, dict) and isinstance(edge.get("destination"), str) and isinstance(edge.get("source"), str):
                predecessors[edge["destination"]].add(edge["source"])
        for level_index, level in enumerate(graph.get("levels") or []):
            for vertex, span in (level.get("spans") or {}).items():
                if not isinstance(span, dict):
                    continue
                attempts = [attempt for attempt in span.get("attempts") or [] if isinstance(attempt, dict)]
                failed = [a for a in attempts if a.get("error") or a.get("status") == 3]
                controls = [a for a in attempts if not a.get("error") and a.get("status") == 2]
                errors = [span.get("error"), *(a.get("error") for a in failed[:4])]
                text = " ".join(e for e in errors if isinstance(e, str))
                stages = [span.get("degrade_stage"), *(a.get("degrade_stage") for a in failed[:3])]
                matched = [layer for layer, pattern in PATTERNS.items()
                           if pattern.search(text) or layer == "F0" and "ZONE_DEGRADE" in stages]
                if len(attempts) > 1:
                    # Retry metadata helps distinguish a retry from repeated execution.
                    matched.append("F4")
                if not matched and span.get("status") != 3:
                    continue
                style = ("attempt", "status", "executor", "degrade_stage", "zone_pref", "error", "time")
                service = execution_service(vertex, span, catalog)
                ref = reference(file, f"/{index}/levels/{level_index}/spans/{vertex}")
                data = {"task_id": task, "task_status": graph.get("task_status"), "service": service,
                        "vertex": vertex, "level": level.get("level"),
                        **{key: small(span[key]) for key in style if key in span},
                        "attempt_count": len(attempts), "attempts": [
                            {key: small(a[key]) for key in style if key in a}
                            for a in [*failed[:1], *controls[:1]]]}
                for layer in dict.fromkeys(matched or ("F1", "F4")):
                    evidence.add(layer, "execution_span", data, [ref], key=(service, text[:400], str(stages)))
                if not isinstance(task, str) or not task or not ({"F1", "F3"} & set(matched)):
                    continue
                callers = {execution_service(name, {}, catalog) for name in predecessors[vertex]}
                callers &= catalog
                callers.discard(service)
                if len(callers) == 1 and service in catalog:
                    comparisons.append((task, next(iter(callers)), service, ref))
    return comparisons, sorted(tasks, key=tasks.get, reverse=True)


def execution_outputs(sample, tasks, evidence):
    """Inspect assistant output fragments and repeats within one execution span."""
    if "F4" not in evidence.groups:
        return
    for task in tasks[:12]:
        relative = f"{sample.namespace}/graph/graph_json/{task}.json"
        graph = sample.json(relative, {})
        if not isinstance(graph, dict):
            continue
        for index, level in enumerate(graph.get("level_details") or []):
            for vertex, span in (level.get("level_spans") or {}).items():
                if not isinstance(span, dict):
                    continue
                messages = span.get("messages") or []
                outputs = defaultdict(list)
                for position, message in enumerate(messages):
                    if (isinstance(message, dict) and message.get("role") == "assistant"
                            and isinstance(content := message.get("content"), str) and content.strip()):
                        outputs[content].append(position)
                for content, positions in outputs.items():
                    value = content.strip()
                    if value.lower().startswith("```json"):
                        value = value[7:].strip().removesuffix("```").strip()
                    parse_error = None
                    if value.startswith(("{", "[")):
                        try:
                            json.loads(value)
                        except ValueError as exc:
                            parse_error = str(exc)[:140]
                    if len(positions) < 2 and parse_error is None:
                        continue
                    data = {"task_id": task, "vertex": vertex, "level": level.get("level"),
                            "attempt_count": len(span.get("attempts") or []), "status": span.get("status"),
                            "identical_assistant_messages": len(positions), "characters": len(content),
                            "json_parse_error": parse_error, "output_end": content[-220:]}
                    refs = [reference(relative, f"/level_details/{index}/level_spans/{vertex}/messages/{pos}")
                            for pos in positions[:2]]
                    evidence.add("F4", "assistant_output", data, refs)
        if len(evidence.groups["F4"]["assistant_output"]) >= 8:
            break


def paired_traces(sample, evidence):
    files, _, edges = read_traces.load(sample)
    if not files:
        return
    ranked = read_traces.query(sample, limit=16)["edges"]
    for row in ranked:
        values = {key: row[key] for key in ("caller", "callee", "calls", "http_errors", "http_status_n",
                                            "caller_duration_us", "callee_duration_us", "first", "last")}
        evidence.add("F1", "mesh_summary", values, row["references"])
        if row["caller"] and row["callee"]:
            evidence.add("F0", "mesh_summary", values, row["references"])
    for (caller, callee), observations in edges.items():
        if not caller or not callee or caller == callee:
            continue
        for _, durations, statuses, ref in observations:
            client, server = statuses
            if client not in (503, 504) and server not in (503, 504):
                continue
            data = {"caller": caller, "callee": callee, "caller_status": client, "callee_status": server,
                    "caller_duration_us": durations[0], "callee_duration_us": durations[1]}
            # The two statuses here belong to the same call. An absent server
            # span cannot give delivery evidence for request drops by itself.
            channel = "boundary" if client == 504 and server is not None and 200 <= server < 300 else "mesh_call"
            for layer in ("F1", "F3"):
                evidence.add(layer, channel, data, [ref])


def controls(telemetry, evidence, ranked_services, comparisons):
    sample = telemetry.sample
    latencies = analyze_latency.query(sample, limit=12)["series"]
    kpis = ("success_rate", "p50", "p90", "p99", "latency")
    for item in latencies:
        for change in item["changes"][:1]:
            evidence.add("F1", "latency_change",
                         {"service": item["service"], "quantile": item["quantile"],
                          **{key: change[key] for key in ("start", "end", "baseline", "current", "baseline_n")}},
                         change["references"])
    for service in list(dict.fromkeys([*ranked_services, *telemetry.services]))[:10]:
        for placement in telemetry.placement_evidence(service)[:2]:
            evidence.add("F0", "placement", {"service": service, **placement},
                         [reference(f"{sample.namespace}/metrics/graph.csv", placement["node"])])
        frame = telemetry.series(service)
        normal = telemetry.series(service, normal=True)
        stats = {}
        for metric in kpis:
            if metric not in frame or (series := frame[metric].dropna()).empty:
                continue
            stats[metric] = {"min": float(series.min()), "median": float(series.median()),
                             "max": float(series.max()), "n": len(series)}
            if metric in normal and not (ref := normal[metric].dropna()).empty:
                stats[metric]["matched_normal_median"] = float(ref.median())
                stats[metric]["matched_normal_n"] = len(ref)
        if stats:
            files = [reference(f"{sample.namespace}/metrics/{name}", service)
                     for name in ("success_rate.csv", "latency.csv") if sample.ns(f"metrics/{name}").is_file()]
            evidence.add("F1", "service_metrics", {"service": service, "metrics": stats}, files)

    compared = set()
    known = set(services(sample))
    for identifier, caller, callee, ref in comparisons:
        key = (identifier, caller, callee)
        if key in compared or caller not in known or callee not in known:
            continue
        compared.add(key)
        result = compare_presence.query(sample, identifier, services=[caller, callee], limit=2)
        rows = result["services"]
        if rows[caller]["count"] and all(rows[service]["scanned_files"] for service in (caller, callee)):
            observed = {"identifier": identifier, "caller": caller, "callee": callee,
                        "window": "whole sample",
                        "presence": {service: {key: row[key] for key in ("count", "first", "last")}
                                     for service, row in rows.items()}}
            refs = [ref, *islice((link for row in rows.values() for link in row["references"]), 3)]
            for layer in ("F1", "F3"):
                evidence.add(layer, "boundary", observed, refs)
        if len(compared) == 3:
            break


def collect(telemetry, ranked_services, budget):
    evidence = Evidence()
    runtime = runtime_observations(telemetry, evidence)
    execution, tasks = execution_observations(telemetry, evidence)
    paired_traces(telemetry.sample, evidence)
    collect_logs(telemetry.sample, evidence)
    execution_outputs(telemetry.sample, tasks, evidence)
    controls(telemetry, evidence, ranked_services, [*runtime, *execution])
    return evidence.bounded(budget)
