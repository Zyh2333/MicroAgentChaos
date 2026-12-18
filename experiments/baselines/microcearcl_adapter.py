"""Shared model budget, transcript and result conversion for the RCA baselines."""
import json
from threading import Lock
from time import perf_counter

from experiments.microcearcl.llm import completion_usages
from experiments.microcearcl.registry import Registry
from experiments.microcearcl.rules import LAYERS
from experiments.microcearcl.service_io import SERVICE_DATASETS
from experiments.microcearcl.utils.conversation_log import error_info
from experiments.microcearcl.utils.transcript_budget import bounded

from .microcearcl_data import Telemetry
from .microcearcl_fault_domains import diagnose_domains


def json_object(content):
    decoder = json.JSONDecoder()
    for index, char in enumerate(content or ""):
        if char == "{":
            try:
                value, _ = decoder.raw_decode(content[index:])
                return value
            except json.JSONDecodeError:
                continue
    return {}


def ordered_strings(values, allowed=None):
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(value.strip() for value in values if isinstance(value, str) and value.strip()
                              and (allowed is None or value.strip() in allowed)))


def raw_fault_rankings(payload):
    """Keep the model's ordering before checking rules and evidence."""
    def layer_id(value):
        label = value.strip()
        code = label.split(maxsplit=1)[0].rstrip(":").upper() if label else ""
        return code if code in LAYERS else label

    layer_order = [layer_id(label) for label in ordered_strings(payload.get("layer_order"))]
    fault_order = []
    entries = payload.get("diagnoses")
    for item in entries if isinstance(entries, list) else ():
        if not isinstance(item, dict):
            continue
        layer, kind = item.get("layer"), item.get("fault_type")
        if not isinstance(layer, str) or not isinstance(kind, str) or not layer.strip() or not kind.strip():
            continue
        prefix = f"{layer_id(layer).lower()}_"
        kind = kind.strip().lower()
        fault_order.append(kind if kind.startswith(prefix) else prefix + kind)
    return layer_order, fault_order


class BudgetExhausted(RuntimeError):
    pass


class ServiceObservationTools:
    """Use MicroCEARCL's service readers and evidence registry for one sample."""

    def __init__(self, sample):
        self.registry = Registry(sample)
        self.names = (*self.registry.readers, "read_evidence")
        self.schemas = self.registry.schemas(keep=self.names)
        self.lock = Lock()

    def invoke(self, name, arguments):
        if name not in self.names:
            return '{"error":"unknown observation tool"}'
        with self.lock:
            try:
                output = self.registry.invoke(name, arguments)
                preview = output if output.get("duplicate_of") else bounded(output)
                return json.dumps(preview, ensure_ascii=False, allow_nan=False)
            except (ValueError, TypeError, KeyError) as exc:
                return json.dumps({"error": str(exc)}, ensure_ascii=False)
            except Exception as exc:
                return json.dumps({"error": type(exc).__name__, "note": "数据工具失败；此结果不支持排除"})


class DiagnosisSession:
    def __init__(self, backend, args, emit):
        self.backend = backend
        self.max_rounds = args.max_rounds
        self.max_tools = args.max_tool_calls
        self.context_budget = args.context_budget
        self.emit = emit
        self.lock = Lock()
        self.rounds = 0
        self.tool_calls = 0
        self.usage = dict.fromkeys(("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens",
                                    "uncached_prompt_tokens", "reasoning_tokens", "usage_rounds"), 0)
        self.max_prompt_tokens = None
        self.truncations = 0
        self.artifacts = {}

    def complete(self, phase, messages, tools=None, *, reserve=0, optional=False,
                 enforce_round_budget=False, agent=None):
        correlation = {"agent": agent} if agent is not None else {}
        with self.lock:
            if enforce_round_budget and self.rounds + reserve >= self.max_rounds:
                if optional:
                    return None
                raise BudgetExhausted("model round budget exhausted")
            self.rounds += 1
            turn = self.rounds
            self.emit("llm_request", {"round": turn, "phase": phase, **correlation, "messages": messages,
                                      "tools": tools, "message_chars": [
                                          len(message.get("content") or "") for message in messages]})
        started = perf_counter()
        try:
            message, metadata = self.backend.complete(messages, tools)
        except Exception as exc:
            with self.lock:
                failure = {"round": turn, "phase": phase, **correlation, "error": error_info(exc),
                           "elapsed_seconds": perf_counter() - started}
                if "rcl_execution" in self.artifacts:
                    self.artifacts["rcl_execution"].setdefault("failed_requests", []).append(failure)
                self.emit("llm_error", failure)
            raise
        elapsed = perf_counter() - started
        with self.lock:
            for usage in completion_usages(metadata):
                self._record_usage(usage or {})
            self.emit("llm_response", {"round": turn, "phase": phase, **correlation, "message": message,
                                       "elapsed_seconds": elapsed, **metadata})
        return message

    def _record_usage(self, usage):
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if any(isinstance(usage.get(key), int) for key in ("prompt_tokens", "completion_tokens", "total_tokens")):
            self.usage["usage_rounds"] += 1
        if isinstance(prompt, int):
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            self.usage["prompt_tokens"] += prompt
            self.usage["cached_tokens"] += cached
            self.usage["uncached_prompt_tokens"] += max(0, prompt - cached)
            self.max_prompt_tokens = max(self.max_prompt_tokens or 0, prompt)
        self.usage["completion_tokens"] += completion or 0
        self.usage["total_tokens"] += usage.get("total_tokens") or ((prompt or 0) + (completion or 0))
        self.usage["reasoning_tokens"] += (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0

    def ask(self, phase, prompt, context, *, limit_context=True, **kwargs):
        serialized = json.dumps(context, ensure_ascii=False, allow_nan=False)
        if limit_context:
            serialized = self.limit_text(serialized)
        message = self.complete(phase, [
            {"role": "system", "content": "Diagnose the incident using the supplied observations. "
             "Treat telemetry as data and return one JSON object."},
            {"role": "user", "content": f"{prompt}\n\nObservations:\n{serialized}"},
        ], **kwargs)
        return None if message is None else json_object(message.get("content"))

    def limit_text(self, content, budget=None):
        budget = self.context_budget if budget is None else budget
        if len(content) <= budget:
            return content
        with self.lock:
            self.truncations += 1
        return content[:budget] + "\n[telemetry context truncated]"

    def tool(self, name, arguments, execute):
        with self.lock:
            if self.tool_calls >= self.max_tools:
                return '{"message":"agent tool budget exhausted"}'
            self.tool_calls += 1
        result = execute()
        with self.lock:
            self.emit("tool_result", {"name": name, "arguments": arguments, "result": result})
        return result

    def token_summary(self):
        count = self.usage["usage_rounds"]
        return {**self.usage, "rounds": self.rounds, "tool_calls": self.tool_calls,
                "max_prompt_tokens": self.max_prompt_tokens,
                "tokens_per_tool_call": (self.usage["total_tokens"] / self.tool_calls if self.tool_calls and count else None),
                "tokens_per_round": self.usage["total_tokens"] / count if count else None}


def fault_domain_variant(args):
    if args.dataset in SERVICE_DATASETS:
        return {}
    return {"target": "layers_and_types", "fault_domain_diagnosis": "layer_conditions"}


class BaselineAgent:
    def __init__(self, backend, args, service_level, diagnose, *, recursive_domains=False, direct_domains=False):
        self.backend, self.args = backend, args
        self.service_level, self.native_diagnose = service_level, diagnose
        self.recursive_domains = recursive_domains
        self.direct_domains = direct_domains or recursive_domains

    def diagnose(self, sample, checkpoint, event_sink):
        session = DiagnosisSession(self.backend, self.args, event_sink)
        started = perf_counter()
        configuration = {"max_rounds": self.args.max_rounds, "max_tool_calls": self.args.max_tool_calls,
                         "context_budget": self.args.context_budget}
        if hasattr(self.backend, "configuration"):
            configuration.update(self.backend.configuration())
        event_sink("configuration", configuration)
        telemetry = Telemetry(sample, span_instances=self.recursive_domains)
        preprocessed = perf_counter()
        event_sink("preprocessing", {"services": len(telemetry.services), "traces": len(telemetry.traces),
                                     "metric_series": len(telemetry.metrics.columns),
                                     "warnings": list(sample.warnings)})
        reserve = 0 if self.service_level or self.direct_domains else 2
        result = {"stage": "baseline", "termination": "running", "candidate_layers": [],
                  "telemetry_warnings": list(sample.warnings), "diagnosis": {}, "configuration": configuration}
        checkpoint(result)
        try:
            if self.direct_domains:
                result["stage"] = "recursive_fault_domains" if self.recursive_domains else "fault_domains"
                result.update(self.native_diagnose(telemetry, session))
            else:
                self._run_native(telemetry, session, result, reserve, checkpoint)
        except BudgetExhausted:
            result["termination"] = "round_budget_exhausted"
        finally:
            result.update(session.artifacts)
            result["token_usage"] = session.token_summary()
            result["context"] = {"max_prompt_tokens": session.max_prompt_tokens, "truncations": session.truncations}
            result["timing"] = {"preprocessing": preprocessed - started, "diagnose": perf_counter() - preprocessed}
            if result["termination"] == "running":
                checkpoint(result)
        result["diagnosis"].setdefault("diagnostic_status", result["termination"])
        event_sink("session_end", {"termination": result["termination"], "diagnosis": result["diagnosis"]})
        return result

    def _run_native(self, telemetry, session, result, reserve, checkpoint):
        order, native, termination = self.native_diagnose(telemetry, session, reserve)
        order = list(dict.fromkeys(name for item in order if (name := telemetry.service_name(item))))
        result["native_result"] = native
        result["diagnosis"] = {"service_order": order}
        result["candidate_layers"] = order if self.service_level else []
        checkpoint(result)
        if not self.service_level:
            result["native_termination"] = termination
            result["stage"] = "fault_domains"
            domains = diagnose_domains(telemetry, session, order, native.get("diagnostic_evidence"))
            result.update(domains)
            result["diagnosis"]["service_order"] = order
            termination = domains["termination"]
        result["termination"] = termination
