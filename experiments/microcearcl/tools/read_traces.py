"""Summarize scoped collector trace pickles without deserializing Python objects."""
from collections import defaultdict
from functools import lru_cache
import math
import pickle
import re
from statistics import median

from agent_rca import _node_to_service

from ..core import number, reference
from .read_topology import TelemetryUnpickler

NAME = "read_traces"
DESCRIPTION = ("汇总原生调用追踪，按指标中的服务名关联端点。可按服务、起止时间（epoch 秒）查询，"
               "返回调用量、HTTP 错误、客户端/服务端耗时和双端传播时间估计。")
PARAMETERS = {"service": {"type": "string"}, "start": {"type": "number"}, "end": {"type": "number"},
              "offset": {"type": "integer", "minimum": 0}}
TRACE_FILES = ("normal.pkl", "abnormal.pkl", "inbound.pkl", "outbound.pkl",
               "abnormal_half.pkl", "inbound_half.pkl", "outbound_half.pkl")
NAMESPACE_IP = re.compile(r"(.+)-[0-9]{1,3}(?:\.[0-9]{1,3}){3}$")


def pair(values, index):
    if isinstance(values, (list, tuple)) and index < len(values):
        item = values[index]
        if isinstance(item, (list, tuple)) and len(item) == 2:
            return item
    return None, None


def load(sample):
    if NAME in sample.cache:
        return sample.cache[NAME]
    services = frozenset(sample.cache["services"])

    @lru_cache(maxsize=4096)
    def endpoint(instance, name):
        if isinstance(instance, str):
            pod, _, suffix = instance.partition(".")
            if suffix:
                match = NAMESPACE_IP.fullmatch(suffix)
                if (match[1] if match else suffix) != sample.namespace:
                    return None
            service = _node_to_service(pod)
            if service in services:
                return service
        return name if isinstance(name, str) and name in services else None

    files, seen, edges = [], set(), defaultdict(list)
    scoped_traces = 0
    for name in TRACE_FILES:
        path = sample.ns("trace") / name
        if not path.is_file():
            continue
        files.append(name)
        relative = str(path.relative_to(sample.path))
        try:
            with path.open("rb") as handle:
                batch_index = 0
                while True:
                    try:
                        traces = TelemetryUnpickler(handle).load()
                    except EOFError:
                        break
                    batch_index += 1
                    if not isinstance(traces, list):
                        raise ValueError("trace batch must be a list")
                    for trace_index, trace in enumerate(traces):
                        if not isinstance(trace, dict) or not isinstance(trace.get("call"), list):
                            continue
                        trace_id = trace.get("traceId")
                        if isinstance(trace_id, str):
                            if trace_id in seen:
                                continue
                            seen.add(trace_id)
                        calls = trace["call"]
                        spans = [trace.get(key) for key in ("timestamp", "latency", "http_status")]
                        matched = False
                        for index in range(len(calls)):
                            names = pair(calls, index)
                            instances = pair(trace.get("call_instance"), index)
                            edge = tuple(endpoint(inst if isinstance(inst, str) else None,
                                                  svc if isinstance(svc, str) else None)
                                         for inst, svc in zip(instances, names))
                            if edge == (None, None):
                                continue
                            matched = True
                            # The collector writes [caller, callee] arrays per call.
                            # Misaligned arrays cannot safely identify which span is local.
                            values = [tuple(v[2 * index + side] if edge[side] and number(v[2 * index + side])
                                            and v[2 * index + side] >= 0 else None for side in (0, 1))
                                      if isinstance(v, list) and len(v) == 2 * len(calls)
                                      else (None, None) for v in spans]
                            ref = reference(relative, f"batch/{batch_index}/trace/{trace_index}/call/{index}")
                            edges[edge].append((*values, ref))
                        scoped_traces += matched
        except (OSError, ValueError, TypeError, pickle.UnpicklingError) as error:
            sample.warn(f"{relative}: {type(error).__name__}; 部分追踪可能无法读取")
    sample.cache[NAME] = (files, scoped_traces, edges)
    return sample.cache[NAME]


def latency_stats(values):
    values = sorted(x for x in values if x is not None and x >= 0)
    if not values:
        return {"n": 0}
    return {"n": len(values), "p50": median(values), "p95": values[math.ceil(len(values) * .95) - 1],
            "max": values[-1]}


def query(sample, service=None, start=None, end=None, offset=0, limit=12):
    if start is not None and end is not None and start >= end:
        raise ValueError("start 必须小于 end")
    files, trace_count, edges = load(sample)
    summaries = []
    for (caller, callee), observations in edges.items():
        if service is not None and service not in (caller, callee):
            continue
        caller_latency, callee_latency, request, response = [], [], [], []
        count = status_count = errors = 0
        first = last = None
        refs = []
        for (sent, received), (client, server), (client_status, server_status), ref in observations:
            stamp = (received if received is not None else sent)
            stamp = stamp / 1_000_000 if stamp is not None else None
            if start is not None and (stamp is None or stamp < start):
                continue
            if end is not None and (stamp is None or stamp >= end):
                continue
            if stamp is not None:
                first = min(first, stamp) if first is not None else stamp
                last = max(last, stamp) if last is not None else stamp
            count += 1
            if not refs:
                refs.append(ref)
            caller_latency.append(client)
            callee_latency.append(server)
            if sent is not None and received is not None:
                if received >= sent:
                    request.append(received - sent)
                if client is not None and server is not None and sent + client >= received + server:
                    response.append(sent + client - received - server)
            statuses = {code for code in (client_status, server_status) if code is not None and 100 <= code <= 599}
            if statuses:
                status_count += 1
                if max(statuses) >= 400:
                    errors += 1
                    if len(refs) < 3 and ref not in refs:
                        refs.append(ref)
        if count:
            summaries.append({"caller": caller, "callee": callee, "calls": count, "http_status_n": status_count,
                              "first": first, "last": last,
                              "http_errors": errors, "caller_duration_us": latency_stats(caller_latency),
                              "callee_duration_us": latency_stats(callee_latency), "request_delay_us": latency_stats(request),
                              "response_delay_us": latency_stats(response), "references": refs})
    summaries.sort(key=lambda row: (-row["http_errors"], -row["calls"], row["caller"] or "", row["callee"] or ""))
    return {"files": files, "sample_trace_count": trace_count, "total_edges": len(summaries),
            "edges": summaries[offset:offset + limit], "next_offset": offset + limit if offset + limit < len(summaries) else None,
            "note": "仅汇总本命名空间端点。null 表示外部或无法识别。双端时间差可能受时钟偏差影响。"}
