"""
coordinator.py – RCLAgent multi-agent coordinator.

Each span in an anomalous trace is assigned a *Dedicated Agent*. Agents are
organised recursively along the trace-graph topology and run in parallel via
an AgentPool. Every agent performs two phases:

    1. self_state_verification – bounded local context, invokes log and
       metric tools to gather evidence for its own span.
    2. consolidation           – synthesises its own evidence with the
       structured reports propagated up from its child agents.

Per-span evidence is recorded in a Global Evidence Graph. The root agent
produces a Root-Level Diagnosis Report, which is combined with the Global
Evidence Graph by the Diagnosis Synthesizer to produce the final ranked list
of root cause candidates.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter

import requests

if __package__:
    from . import config, tools_gpt
else:
    import config
    import tools_gpt

search_logs_function = tools_gpt.search_logs_function
search_fluctuating_metrics_function = tools_gpt.search_fluctuating_metrics_function
print_result_function = tools_gpt.print_result_function


def chat_api(prompts, tools):
    if __package__:
        from .llm import chat_api as generate
    else:
        from llm import chat_api as generate
    return generate(prompts, tools)


BASE_URL = config.TOOL_SERVER_URL


# ── HTTP helpers ──────────────────────────────────────────────────────────────

def _pack_params(d) -> str:
    if isinstance(d, str):
        d = json.loads(d)
    return "&".join(f"{k.strip()}={str(v).strip()}" for k, v in d.items())


def _get(path: str, params: dict) -> str:
    url = f"{BASE_URL}/{path}?{_pack_params(params)}"
    try:
        r = requests.get(url, timeout=15)
        return r.content.decode("utf-8")
    except Exception as exc:
        return f"[tool error] {exc}"


def _query_children(parent_span_id: str) -> list:
    url = f"{BASE_URL}/search_traces"
    try:
        r    = requests.get(url, params={"parent_span_id": parent_span_id}, timeout=10)
        text = r.text.replace("NaN", "null").replace("Infinity", '"Infinity"')
        data = json.loads(text)
        return data if isinstance(data, list) else []
    except Exception as exc:
        print(f"[warn] query_children({parent_span_id}): {exc}")
        return []


def _fetch_span(span_id: str) -> dict:
    url = f"{BASE_URL}/search_span"
    try:
        r    = requests.get(url, params={"span_id": span_id}, timeout=10)
        text = r.text.replace("NaN", "null").replace("Infinity", '"Infinity"')
        data = json.loads(text)
        if isinstance(data, list) and data:
            return data[0]
    except Exception as exc:
        print(f"[warn] fetch_span({span_id}): {exc}")
    return {"span_id": span_id}


# ── Global Evidence Graph ─────────────────────────────────────────────────────

class GlobalEvidenceGraph:
    """Directed span dependencies with each agent's own evidence as node attributes."""

    def __init__(self, trace_id=None, trace_edges=()):
        self.trace_id = trace_id
        self._nodes = {}
        self._edges = {(parent, child): () for parent, child in trace_edges}

    @property
    def nodes(self):
        return list(self._nodes.values())

    def add_span(self, span_id, service_name, parent_span_id=None, via_span_ids=(), *, original_span_id=None):
        node = self._nodes.setdefault(span_id, {"span_id": span_id, "service_name": service_name, "evidence": ""})
        if original_span_id is not None:
            node["original_span_id"] = original_span_id
        if parent_span_id is not None:
            self._edges.setdefault((parent_span_id, span_id), via_span_ids)

    def record(self, span_id: str, service_name: str, evidence: str, *, error=None):
        self.add_span(span_id, service_name)
        self._nodes[span_id]["evidence"] = evidence
        if error is not None:
            self._nodes[span_id]["error"] = error

    def abnormal_nodes(self) -> list:
        result = []
        for node in self.nodes:
            ev = node.get("evidence", "")
            if isinstance(ev, str) and ('"is_abnormal": true' in ev.lower() or "abnormal" in ev.lower()):
                result.append(node)
        return result

    def snapshot(self):
        from experiments.baselines.microcearcl_adapter import json_object

        nodes = []
        for node in self.nodes:
            text = node["evidence"]
            attributes = {"is_abnormal": None, "key_symptoms": None, "hypothesis": None}
            parsed = json_object(text)
            if parsed:
                attributes.update({key: value for key, value in parsed.items()
                                   if key not in ("span_id", "service_name")})
                if not isinstance(attributes["is_abnormal"], bool):
                    attributes["is_abnormal"] = None
            elif text:
                attributes["text"] = text
            if "error" in node:
                attributes["error"] = node["error"]
            nodes.append({**node, "evidence": attributes})
        edges = []
        for (parent, child), omitted in self._edges.items():
            if parent in self._nodes and child in self._nodes:
                edge = {"parent_span_id": parent, "child_span_id": child}
                if omitted:
                    edge["via_span_ids"] = omitted
                edges.append(edge)
        return {"trace_id": self.trace_id, "nodes": nodes, "edges": edges}


# ── Agent pool ────────────────────────────────────────────────────────────────

class AgentPool:
    def __init__(self, max_parallel: int = config.MAX_AGENT_PARALLEL):
        self._executor = ThreadPoolExecutor(max_workers=max_parallel)

    def submit(self, fn, *args, **kwargs):
        return self._executor.submit(fn, *args, **kwargs)

    def shutdown(self):
        self._executor.shutdown(wait=True)


# ── System prompt (dataset-aware) ──────────────────────────────────────────────

_SYSTEM_PROMPTS = {
    "aiops2022": """
You are a Root Cause Localization (RCL) agent in a microservice system.
A user-reported failure has occurred. Your task is to identify the DEEPEST
ROOT CAUSE SERVICE that initiated the failure chain.

The system is a HipsterShop microservice application. Known services:
  adservice, cartservice, checkoutservice, currencyservice, emailservice,
  frontend, paymentservice, productcatalogservice, recommendationservice,
  shippingservice
Each service has pods named like <service>-0, <service>-1, <service>-2,
and a secondary variant <service>2-0. Nodes are named node-1 through node-6.

IMPORTANT: Use the EXACT names above (e.g. "paymentservice" not "payment-service").
""",
    "nezha": """
You are a Root Cause Localization (RCL) agent in a microservice system.
A user-reported failure has occurred. Your task is to identify the ROOT CAUSE
SERVICE that initiated the failure chain.

The system is a TrainTicket microservice application. Known services:
  ts-gateway-service, ts-auth-service, ts-basic-service, ts-config-service,
  ts-contacts-service, ts-delivery-service, ts-execute-service, ts-food-service,
  ts-inside-payment-service, ts-order-service, ts-order-other-service,
  ts-payment-service, ts-preserve-service, ts-preserve-other-service,
  ts-price-service, ts-route-service, ts-seat-service, ts-security-service,
  ts-station-service, ts-station-food-service, ts-train-service,
  ts-train-food-service, ts-travel-service, ts-travel2-service,
  ts-user-service, ts-verification-code-service, ts-assurance-service
Pods have K8s names like ts-contacts-service-866bd68c97-xcqfx.
When identifying root causes, use the SERVICE name (e.g. "ts-contacts-service"),
not the full pod name.

Use the available trace, metric, and log evidence to infer the most likely root-cause service. Do not rely on dataset-specific service priors; rank candidates only according to the evidence observed in the current failure instance.
""",
    "re2ob": """
You are a Root Cause Localization (RCL) agent in a microservice system.
A user-reported failure has occurred. Your task is to identify the DEEPEST
ROOT CAUSE SERVICE that initiated the failure chain.

The system is an Online Boutique (HipsterShop) microservice application. Known services:
  adservice, cartservice, checkoutservice, currencyservice, emailservice,
  frontend, frontendservice, paymentservice, productcatalogservice,
  recommendationservice, shippingservice, redis
Use the exact service names as they appear in trace data.
""",
}

_COMMON_GUIDELINES = """
Guidelines:
- Always assume the trace contains a real fault.
- ERROR/EXCEPTION logs are the #1 indicator of a root cause. A service with
  error logs should always be ranked above one with only latency anomalies.
- Fluctuating metrics (CPU, memory spikes) are the #2 indicator.
- High latency alone is a WEAK signal — it usually means victim, not cause.
- Do NOT blame the frontend/gateway unless evidence clearly points there.
- Return ONLY valid JSON when asked for structured output; no markdown fences.
"""

SYSTEM_PROMPT = _SYSTEM_PROMPTS.get(config.DATASET_TYPE, _SYSTEM_PROMPTS["aiops2022"]) + _COMMON_GUIDELINES


# ── Dedicated Agent ───────────────────────────────────────────────────────────

class DedicatedAgent:
    """
    One agent per span.  Analyses its own span in bounded context, then
    consolidates downstream evidences from child agents.
    """

    def __init__(self, span_id: str, raw: dict, pool: AgentPool, geg: GlobalEvidenceGraph, runtime=None):
        self.span_id   = span_id
        self.raw       = raw
        self.pool      = pool
        self.geg       = geg
        self.runtime = runtime
        self.failure_domains = getattr(runtime, "failure_domains", False)
        self.system_prompt = runtime.system_prompt if runtime is not None else SYSTEM_PROMPT
        self.children  = []
        self.self_evidence: str = ""
        self.context = {"trace_id": raw.get("trace_id"), "span_id": span_id,
                        "depth": 0, "parent_span_id": None}

    def add_child(self, child):
        self.children.append(child)

    # ── step 1: self-state verification ──────────────────────────────────────

    def self_state_verification(self) -> str:
        if self.failure_domains:
            observed = self.runtime.span_input(self.raw)
            prompt = f"""Analyze the following span for root cause.
Span: {json.dumps(observed, ensure_ascii=False, default=str)}

Use the available log and metric tools for this span. Use the execution graph,
runtime events, topology or two-sided comparison tools when they can resolve an
uncertain boundary. Start with the span's own service, task and observed time.
Check all fault domains against their R, CF and C rules. Report missing evidence
as unknown. Separate observed symptoms from a hypothesis about the originating fault.
Summarize self-state evidence as JSON:
{{"span_id":"...","service_name":"...","is_abnormal":true,
  "key_symptoms":"...","hypothesis":"...","layer_observations":[
    {{"layer":"...","rule_ids":[],"evidence_ids":[],"finding":"..."}}]}}"""
            return self._verify_span(prompt, self.runtime.span_tools)

        if self.runtime is not None:
            prompt = f"""Analyse the following span for self-contained anomalies.

Span data:
{json.dumps(self.raw, indent=2, ensure_ascii=False, default=str)}

Steps:
1. Start with the span's service and timestamp. Use read_metrics and read_traces for
   metric changes and observed calls. Use read_metric_series or analyze_latency to check
   relevant time windows. Trace and span timestamps are in epoch seconds and span durations
   are in microseconds.
2. Distinguish an originating failure from a propagated symptom using caller and callee
   evidence. Use read_evidence to retrieve and cite the original records. Report missing
   evidence as unknown.
3. Return one JSON object with span_id, service_name, is_abnormal, has_metric_anomaly,
   key_symptoms, hypothesis and evidence_ids. Base the assessment on this span and its evidence.
"""
            return self._verify_span(prompt, self.runtime.span_tools)

        prompt = f"""Analyse the following span for self-contained anomalies.

Span data:
{json.dumps(self.raw, indent=2, ensure_ascii=False, default=str)}

Steps:
1. Call search_logs with the service name and timestamp from this span (pass an empty timestamp if unavailable).
   Pay special attention to ERROR/EXCEPTION severity logs — these are the
   strongest indicators of a root cause.
2. Call search_fluctuating_metrics with the same service name and timestamp.
   Look for metrics where current_mean significantly exceeds regular_mean.
3. Determine whether THIS span shows anomaly symptoms.

IMPORTANT evidence ranking:
- ERROR/EXCEPTION logs → strong anomaly signal (set has_error_logs=true)
- Metric deviations (current_mean >> regular_mean) → moderate signal
- High latency alone → WEAK signal (may just be a victim of downstream issues)

Use the tools iteratively.  Once you have enough evidence produce a final
JSON conclusion (no markdown):
{{
  "span_id": "...",
  "service_name": "...",
  "is_abnormal": true/false,
  "has_error_logs": true/false,
  "has_metric_anomaly": true/false,
  "key_symptoms": "brief summary or null",
  "hypothesis": "why it might be faulty or not"
}}"""

        return self._verify_span(prompt, [search_logs_function, search_fluctuating_metrics_function])

    def _verify_span(self, prompt, tools):
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": prompt},
        ]
        tool_names = {t["function"]["name"] for t in tools}

        seen_tool_requests = set()
        while True:
            if self.runtime is None:
                content, tool_calls = chat_api(messages, tools=tools)
            else:
                response = self.runtime.verify(messages, tools, initial=not seen_tool_requests, agent=self.context)
                if response is None:
                    break
                content, tool_calls = response

            if not tool_calls:
                if content.strip():
                    return content.strip()
                break

            # A repeated batch indicates a protocol loop rather than useful additional evidence.
            request_signature = tuple(
                (tc.get("function", {}).get("name", ""), tc.get("function", {}).get("arguments", ""))
                for tc in tool_calls
            )
            if request_signature in seen_tool_requests:
                break
            seen_tool_requests.add(request_signature)

            # ── correct OpenAI multi-turn tool-call protocol ──
            messages.append({
                "role":       "assistant",
                "content":    content or "",
                "tool_calls": tool_calls,
            })
            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                try:
                    raw_args = tc["function"]["arguments"]
                    fn_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except (json.JSONDecodeError, TypeError):
                    fn_args = {}
                if fn_name not in tool_names or not isinstance(fn_args, dict):
                    tool_result = f"Invalid tool request: {fn_name}"
                elif self.runtime is None:
                    tool_result = _get(fn_name, fn_args)
                else:
                    tool_result = self.runtime.tool(fn_name, fn_args, self.raw, agent=self.context)
                messages.append({
                    "role":         "tool",
                    "tool_call_id": tc.get("id", ""),
                    "content":      tool_result,
                })

        # Fallback: ask for structured conclusion after tool rounds.
        if self.failure_domains:
            fallback = ("Return the self-state JSON requested at the beginning. Use the tool observations "
                        "and cite their record IDs with the relevant rule IDs. Mark insufficient evidence unknown.")
        elif self.runtime is not None:
            fallback = ("Return the self-state JSON requested at the beginning. Cite record IDs from the metric "
                        "and trace observations, and mark insufficient evidence unknown.")
        else:
            fallback = f"""Based on all retrieved evidence above, produce a final
JSON conclusion for this span (no markdown):
{{
  "span_id": "{self.span_id}",
  "service_name": "{self.raw.get('cmdb_id', self.raw.get('service_name', 'unknown'))}",
  "is_abnormal": true/false,
  "key_symptoms": "brief summary or null",
  "hypothesis": "..."
}}"""
        messages.append({"role": "user", "content": fallback})
        if self.runtime is None:
            final_content, _ = chat_api(messages, tools=None)
            return final_content.strip()
        response = self.runtime.verify(messages, None, initial=False, agent=self.context)
        if response is None:
            return json.dumps({"span_id": self.span_id, "reason": "self-state round budget exhausted",
                               "observations": [item["content"] for item in messages if item["role"] == "tool"]},
                              ensure_ascii=False)
        return response[0].strip()

    # ── step 2: consolidation (called after all children have finished) ──────

    def consolidate(self, downstream: list) -> str:
        self_evidence = self.self_evidence
        child_evidence = json.dumps(downstream, indent=2, ensure_ascii=False)
        if self.runtime is not None:
            self_evidence, child_evidence = self.runtime.bound_evidence(self_evidence, child_evidence)
        if self.failure_domains:
            prompt = f"""Span: {json.dumps(self.raw, ensure_ascii=False, default=str)}

Downstream evidences from children:
{child_evidence}

Your own self-evidence:
{self_evidence}

Task: Synthesize this evidence into a locally consolidated root cause
hypothesis to propagate to the parent agent. Explain whether a child or this
span better explains the original fault. Carry forward rule IDs, observation
IDs and uncertainty. Distinguish the fault boundary from propagation symptoms.
Output JSON only:
{{"span_id":"...","service_name":"...","local_root_cause":"service name or self",
  "reason":"...","confidence":0.0,"layer_hypotheses":[
    {{"layer":"...","fault_type":"...","rule_ids":[],"evidence_ids":[],"reason":"..."}}]}}"""
            messages = [{"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt}]
            return self.runtime.complete("consolidation", messages, agent=self.context)[0]

        if self.runtime is not None:
            rules = """- Compare this span with downstream findings to distinguish local failure and propagation.
- Prefer the origin supported by consistent caller/callee observations or metric changes.
- Preserve record IDs on which the hypothesis depends. State uncertainty when coverage is incomplete."""
            fields = '"evidence_ids": []'
        else:
            rules = """- A child/descendant with ERROR LOGS is almost certainly the root cause.
  Propagate that service upward with high confidence.
- If multiple children are abnormal, prefer the one with ERROR LOGS over
  one with only latency or metric anomalies.
- If a child reports a root cause from even deeper (with error logs),
  propagate THAT upward.
- Only blame the current span if NO downstream child has error logs.
- High latency in the current span is usually CAUSED BY a slow child —
  this is NOT sufficient evidence to blame the current span."""
            fields = '"has_error_logs": true/false'
        consolidation = f"""You are analysing span: {json.dumps(self.raw, ensure_ascii=False, default=str)}

Your own self-evidence:
{self_evidence}

Downstream evidences from {len(downstream)} child span(s):
{child_evidence}

Task: Synthesise these into a LOCAL root-cause hypothesis for your parent.
CRITICAL REASONING RULES:
{rules}
- Output JSON only (no markdown):
{{
  "span_id": "...",
  "service_name": "...",
  "local_root_cause": "service name",
  {fields},
  "reason": "...",
  "confidence": 0.0
}}"""
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user",   "content": consolidation},
        ]
        if self.runtime is not None:
            return self.runtime.complete("consolidation", messages, agent=self.context)[0]
        content, _ = chat_api(messages, tools=None)
        return content


# ── Trace graph construction ──────────────────────────────────────────────────

def build_trace_graph(root_span_id: str) -> dict:
    root_raw = _fetch_span(root_span_id)
    visited = set()

    def dfs(span_id: str, raw: dict) -> dict:
        node = {"span_id": span_id, "raw": raw, "children": []}
        if span_id in visited:
            return node
        visited.add(span_id)
        seen_ids = set()
        for child_row in _query_children(span_id):
            child_id = child_row.get("span_id")
            if not child_id or child_id in seen_ids:
                continue
            seen_ids.add(child_id)
            node["children"].append(dfs(child_id, child_row))
        return node

    return dfs(root_span_id, root_raw)


def build_agent_tree(trace_node: dict, pool: AgentPool, geg: GlobalEvidenceGraph, runtime=None, *,
                     depth=0, parent_span_id=None) -> DedicatedAgent:
    span_id = trace_node.get("span_id", "unknown")
    raw     = trace_node.get("raw", {})
    agent   = DedicatedAgent(span_id, raw, pool, geg, runtime)
    agent.context.update(depth=depth, parent_span_id=parent_span_id)
    service_name = raw.get("cmdb_id", raw.get("service_name", span_id))
    geg.add_span(span_id, service_name, parent_span_id, trace_node.get("via_span_ids", ()),
                 original_span_id=raw.get("original_span_id"))
    if runtime is not None:
        runtime.create_agent_session(agent.context)
    for child in trace_node.get("children", []):
        agent.add_child(build_agent_tree(child, pool, geg, runtime, depth=depth + 1, parent_span_id=span_id))
    return agent


# ── Service name normalisation ─────────────────────────────────────────────────

# Service base names — loaded from config for the active dataset.
_KNOWN_SERVICES = config.get_known_services()

def _normalise_name(name: str) -> str:
    """
    Fix common LLM hallucinations like 'payment-service' → 'paymentservice',
    'checkout-service' → 'checkoutservice', etc.
    """
    low = name.lower().strip()
    # Already valid?
    base = low.rsplit("-", 1)[0] if low[-1:].isdigit() else low
    if base in _KNOWN_SERVICES:
        return low
    # Try removing hyphens: "payment-service-0" → "paymentservice-0"
    dehyphen = low.replace("-service", "service").replace("-cart", "-cart")
    base2 = dehyphen.rsplit("-", 1)[0] if dehyphen[-1:].isdigit() else dehyphen
    if base2 in _KNOWN_SERVICES:
        return dehyphen
    # Try without any hyphens in the service part
    parts = low.split("-")
    if len(parts) >= 2 and parts[-1].isdigit():
        svc = "".join(parts[:-1])
        if svc in _KNOWN_SERVICES:
            return f"{svc}-{parts[-1]}"
    elif len(parts) >= 2:
        svc = "".join(parts)
        if svc in _KNOWN_SERVICES:
            return svc
    return low


def _normalise_results(result: dict) -> dict:
    """Normalise all root_causes names and deduplicate."""
    rcs = result.get("root_causes", [])
    seen = set()
    normalised = []
    for rc in rcs:
        n = _normalise_name(rc)
        if n not in seen:
            seen.add(n)
            normalised.append(n)
    result["root_causes"] = normalised
    return result


# ── Top-level diagnosis ───────────────────────────────────────────────────────

def _progress(message):
    print(f"[RCLAgent-V2] {message}", flush=True)


def _collect_agents_by_depth(agent: "DedicatedAgent", depth: int = 0, result: dict = None) -> dict:
    """Collect all agents grouped by their depth in the tree (for BFS execution)."""
    if result is None:
        result = {}
    result.setdefault(depth, []).append(agent)
    for child in agent.children:
        _collect_agents_by_depth(child, depth + 1, result)
    return result


def inspect_trace(trace_graph: dict, max_parallel: int = config.MAX_AGENT_PARALLEL, *, runtime=None) -> dict:
    reports, geg = _inspect_trace_evidence([trace_graph], max_parallel, runtime)
    return _root_diagnosis(geg.nodes, reports[0]["root_level_report"], runtime,
                           evidence_graphs=[geg.snapshot()] if runtime is not None else None)


def _inspect_trace_evidence(roots, max_parallel, runtime, *, plan=None):
    geg = GlobalEvidenceGraph(plan["trace_id"], plan.get("trace_edges", ())) if plan else GlobalEvidenceGraph()
    pool = AgentPool(max_parallel)

    try:
        root_agents = [build_agent_tree(root, pool, geg, runtime) for root in roots]
        depth_map = {}
        for index, root_agent in enumerate(root_agents, 1):
            service = root_agent.raw.get("cmdb_id") or root_agent.raw.get("service_name")
            _progress(f"root_agent {index}/{len(root_agents)} ready "
                      f"span_id={root_agent.span_id!r} service={service!r} "
                      f"children={len(root_agent.children)}")
            _collect_agents_by_depth(root_agent, result=depth_map)
        reports = _verify_and_consolidate(pool, root_agents, depth_map, runtime)
        for index, report in enumerate(reports, 1):
            _progress(f"root_agent {index}/{len(reports)} report ready span_id={report['span_id']!r}")
    finally:
        pool.shutdown()
        if plan is not None:
            runtime.record_evidence_graph(geg.snapshot())
    return reports, geg

def _verify_and_consolidate(pool, root_agents, depth_map, runtime):
    all_agents = [agent for depth in sorted(depth_map) for agent in depth_map[depth]]
    total_spans = len(all_agents)
    started = perf_counter()
    _progress(f"Phase 1 self_state_verification started spans={total_spans}")
    futures = {pool.submit(a.self_state_verification): a for a in all_agents}
    failure = None
    for completed, f in enumerate(as_completed(futures), 1):
        agent = futures[f]
        service_name = agent.raw.get("cmdb_id", agent.raw.get("service_name", agent.span_id))
        try:
            agent.self_evidence = f.result()
        except Exception as exc:
            _progress(f"Phase 1 self_state_verification error span_id={agent.span_id!r} "
                      f"error={type(exc).__name__}")
            if runtime is not None:
                agent.geg.record(agent.span_id, service_name, "", error=type(exc).__name__)
                runtime.record_agent(agent.context, "self_state_verification", error=exc)
                if failure is None:
                    failure = exc
                continue
            agent.self_evidence = f'{{"error": "{exc}"}}'
        agent.geg.record(agent.span_id, service_name, agent.self_evidence)
        if runtime is not None:
            runtime.record_agent(agent.context, "self_state_verification", output=agent.self_evidence)
        _progress(f"Phase 1 self_state_verification progress {completed}/{total_spans} "
                  f"span_id={agent.span_id!r} service={service_name!r}")
    if failure is not None:
        raise failure
    _progress(f"Phase 1 self_state_verification finished elapsed={perf_counter() - started:.2f}s")

    # Phase 2: Consolidate bottom-up, one depth level at a time.
    # Leaves (max depth) have no children — their consolidation is just self_evidence.
    max_depth = max(depth_map.keys())
    # Store consolidation results keyed by agent id.
    consolidation_results = {}
    started = perf_counter()
    _progress(f"Phase 2 consolidation started spans={total_spans} max_depth={max_depth}")

    for depth in range(max_depth, -1, -1):
        agents_at_depth = depth_map[depth]
        _progress(f"Phase 2 consolidation depth={depth} started spans={len(agents_at_depth)}")
        futures_c = {}
        for agent in agents_at_depth:
            downstream = [consolidation_results[id(c)] for c in agent.children
                          if id(c) in consolidation_results and consolidation_results[id(c)]]
            futures_c[pool.submit(agent.consolidate, downstream)] = agent
        for f in as_completed(futures_c):
            agent = futures_c[f]
            try:
                consolidation_results[id(agent)] = f.result()
            except Exception as exc:
                _progress(f"Phase 2 consolidation error depth={depth} span_id={agent.span_id!r} "
                          f"error={type(exc).__name__}")
                if runtime is not None:
                    runtime.record_agent(agent.context, "consolidation", error=exc)
                    if failure is None:
                        failure = exc
                    continue
                consolidation_results[id(agent)] = f'{{"error": "{exc}"}}'
            if runtime is not None:
                runtime.record_agent(agent.context, "consolidation", output=consolidation_results[id(agent)])
        if failure is not None:
            raise failure
        _progress(f"Phase 2 consolidation depth={depth} finished "
                  f"progress={len(consolidation_results)}/{total_spans}")
    _progress(f"Phase 2 consolidation finished elapsed={perf_counter() - started:.2f}s")

    return [{"span_id": root.span_id, "root_level_report": consolidation_results[id(root)]}
            for root in root_agents]


def _collect_trace_reports(plans, max_parallel, runtime):
    plans = tuple(plans)
    runtime.record_plans(plans, max_parallel)
    _progress(f"Plans ready traces={len(plans)} spans={sum(plan['spans'] for plan in plans)} "
              f"max_parallel={max_parallel}")
    traces = []
    for index, plan in enumerate(plans, 1):
        started = perf_counter()
        _progress(f"Plan {index}/{len(plans)} started trace_id={plan['trace_id']!r} "
                  f"source={plan['source']!r} spans={plan['spans']}/{plan['available_spans']} "
                  f"roots={len(plan['roots'])}")
        reports, geg = _inspect_trace_evidence(plan["roots"], max_parallel, runtime, plan=plan)
        traces.append({key: value for key, value in plan.items() if key not in ("roots", "trace_edges")} | {
            "root_reports": reports, "span_evidence": geg.nodes, "evidence_graph": geg.snapshot()})
        _progress(f"Plan {index}/{len(plans)} finished trace_id={plan['trace_id']!r} "
                  f"root_reports={len(reports)} elapsed={perf_counter() - started:.2f}s")
    return traces


def _trace_root_reports(traces):
    from experiments.baselines.microcearcl_adapter import json_object

    result = []
    for trace in traces:
        reports = []
        for report in trace["root_reports"]:
            span_id = report["span_id"]
            text = report["root_level_report"]
            payload = json_object(text) or {"text": text}
            # The Agent tree owns the ID. A model can echo an original ID
            # from the trace or use a different spelling in its JSON.
            payload["span_id"] = span_id
            reports.append({"span_id": span_id, "root_level_report": payload})
        result.append({"trace_id": trace["trace_id"], "reports": reports,
                       "analyzed_spans": trace["spans"], "available_spans": trace["available_spans"]})
    return result


def inspect_service_traces(plans, max_parallel, *, runtime):
    """Give the root agent the reports and span evidence from every selected trace."""
    traces = _collect_trace_reports(plans, max_parallel, runtime)
    span_evidence = [node for trace in traces for node in trace["span_evidence"]]
    root_diagnosis = _root_diagnosis(span_evidence, _trace_root_reports(traces), runtime,
                                    evidence_graphs=[trace["evidence_graph"] for trace in traces],
                                    across_traces=True)
    return {"traces": traces, "root_diagnosis": root_diagnosis}


def inspect_failure_traces(plans, max_parallel, *, runtime):
    """Recursively inspect each retained span before issuing one sample-level diagnosis."""
    traces = _collect_trace_reports(plans, max_parallel, runtime)
    return {"traces": traces, "root_response": _root_diagnosis_failure_layers_types(traces, runtime)}


def _root_diagnosis_failure_layers_types(traces, runtime):
    from experiments.microcearcl.rules import LAYERS, TYPES, counterfactuals, predictions

    root_reports = _trace_root_reports(traces)
    reports, evidence = runtime.bound_graph_context(root_reports, [trace["evidence_graph"] for trace in traces])
    allowed_values = "\n".join(
        f"{layer} | {', '.join(predictions(layer))} | {', '.join(counterfactuals(layer))} | {', '.join(TYPES[layer])}"
        for layer in LAYERS)
    prompt = f"""You are the ROOT AGENT producing the final failure layer and type diagnosis.

Root-level reports propagated from the recursive trace trees:
{reports}

Global Evidence Graph with one node per analyzed span and its self-state evidence.
The reports and graph use the same retained span IDs. Edges point from parent to
child. original_span_id and via_span_ids refer to the input trace, before renumbering:
{evidence}

Follow the graph dependencies to distinguish originating failures from propagation.
Use the reports and span evidence to locate the original failure boundary. Compare
independent trace branches where possible. Assess all layers against their R, CF
and C rules. Mark missing or ambiguous coverage unknown.

Output constraints
- Use the exact short layer ID in assessments, layer_order, and diagnoses, for
  example "F1". Put full layer names only in explanation.
- For state "supported", rule_ids must contain one or more same-layer R rule IDs
  only. For state "contradicted", rule_ids must contain one or more same-layer
  CF rule IDs only. Discuss other rules and controls in explanation. Use an empty
  rule_ids array for state "unknown".
- Cite original record-level evidence IDs exactly as provided. A supported or
  contradicted assessment and each diagnosis need evidence_ids. For request and
  response drops, cite both endpoint records from the same compare_presence
  query and distinguish their phases.
- Include a layer in layer_order only when it has a "supported" assessment.
  Each diagnosis must use a ranked layer and an exact fault_type from its row
  below. Give a nonempty explanation. Order diagnoses by likelihood. Use empty
  rankings when the evidence is insufficient.

Layer ID | supported rule_ids | contradicted rule_ids | fault_type
{allowed_values}

Check all fields against these constraints and return one JSON object.
{{"assessments":[{{"layer":"<layer ID>","state":"supported|unknown|contradicted",
  "rule_ids":[],"evidence_ids":[],"explanation":"..."}}],
  "layer_order":[],
  "diagnoses":[{{"layer":"<layer ID>","fault_type":"<type ID>","evidence_ids":[],"explanation":"..."}}]}}"""
    messages = [{"role": "system", "content": runtime.system_prompt},
                {"role": "user", "content": prompt}]
    started = perf_counter()
    _progress(f"Final root_agent failure layer/type diagnosis started traces={len(traces)}")
    content, _ = runtime.complete("root_diagnosis_failure_layers_types", messages,
                                  agent={"role": "sample_root"})
    _progress(f"Final root_agent failure layer/type diagnosis finished elapsed={perf_counter() - started:.2f}s")
    return content


def _root_diagnosis(span_evidence, root_level_report, runtime, *, evidence_graphs=None, across_traces=False):
    # Build a compact evidence summary focusing on error logs
    error_log_services = []
    metric_anomaly_services = []
    for node in span_evidence:
        ev = node.get("evidence", "")
        if isinstance(ev, str):
            if "has_error_logs" in ev and '"has_error_logs": true' in ev.lower():
                error_log_services.append(node["service_name"])
            elif '"is_abnormal": true' in ev.lower():
                metric_anomaly_services.append(node["service_name"])

    evidence_hint = ""
    if error_log_services:
        evidence_hint = f"\n⚠️ Services with ERROR LOGS (strongest evidence): {', '.join(sorted(set(error_log_services)))}"
    if metric_anomaly_services:
        evidence_hint += f"\n⚡ Services with metric anomalies only: {', '.join(sorted(set(metric_anomaly_services)))}"

    if runtime is None:
        report_for_prompt = root_level_report
        evidence_summary = json.dumps(span_evidence, ensure_ascii=False, indent=2)
    else:
        report_for_prompt, evidence_summary = runtime.bound_graph_context(root_level_report, evidence_graphs)
        evidence_summary = ("The reports and graph use the same retained span IDs. Edges point from parent to child. "
                            "original_span_id and via_span_ids refer to the input trace, before renumbering.\n"
                            + evidence_summary)
    scope = ("all selected traces in this sample" if across_traces else "the current trace")
    sources = "metric and trace evidence" if runtime is not None else "metric and log evidence"
    ranking_scope = ("Compare evidence across traces to distinguish recurring causes from propagation symptoms."
                     if across_traces else "Consider all three granularity levels: service, pod, node.")
    final_prompt = f"""You are the ROOT AGENT producing the FINAL diagnosis.

Root-Level Diagnosis Report (from recursive agent trees):
{report_for_prompt}

Global Evidence Graph ({len(span_evidence)} span evidences collected):
{evidence_summary}
{evidence_hint}

Goal: identify the root-cause service.

Ranking instructions:
1. Rank candidates according to the {sources} observed in {scope}.
2. Prefer components whose abnormal evidence can causally explain upstream symptoms.
3. {ranking_scope}
4. You MUST call the `print_results` function with at least 10 candidates.
   Do not output anything else."""

    if runtime is not None:
        final_prompt = final_prompt.replace(
            "with at least 10 candidates", "with the observed candidates, up to 10")
    messages = [
        {"role": "system", "content": runtime.system_prompt if runtime is not None else SYSTEM_PROMPT},
        {"role": "user",   "content": final_prompt},
    ]
    started = perf_counter()
    _progress(f"Final root_agent service diagnosis started span_evidence={len(span_evidence)}")
    if runtime is not None:
        content, tool_calls = runtime.complete("root_diagnosis", messages, runtime.result_tools,
                                               agent={"role": "sample_root" if across_traces else "trace_root"})
    else:
        content, tool_calls = chat_api(messages, tools=[print_result_function])

    result = None
    for call in tool_calls:
        function = call.get("function", {})
        if function.get("name") != "print_results":
            continue
        try:
            args = function["arguments"]
            parsed = json.loads(args) if isinstance(args, str) else args
            if isinstance(parsed.get("root_causes"), list):
                result = parsed if runtime is not None else _normalise_results(parsed)
                break
        except (AttributeError, KeyError, TypeError, ValueError):
            continue

    # Fallback: extract JSON from plain text.
    if result is None:
        try:
            start = content.find("{")
            end   = content.rfind("}") + 1
            if start >= 0 and end > start:
                parsed = json.loads(content[start:end])
                if isinstance(parsed.get("root_causes"), list):
                    result = parsed if runtime is not None else _normalise_results(parsed)
        except Exception:
            pass

    if result is None:
        result = {
            "root_causes": ["unknown"],
            "note":        "model did not call print_results",
            "raw_content": content,
        }

    if runtime is not None:
        result["root_level_report"] = (json.dumps(root_level_report, ensure_ascii=False)
                                       if isinstance(root_level_report, list) else root_level_report)
    _progress(f"Final root_agent service diagnosis finished elapsed={perf_counter() - started:.2f}s")
    return result


# ── Evidence-based re-ranking (Nezha post-processing) ────────────────────────

import re as _re

def _svc_base(name: str) -> str:
    """Extract service base name from pod name or service name.
    Requires hash segments to contain at least one digit to avoid matching
    service-name components like 'travel' or 'service'.
    """
    low = name.lower()
    m = _re.match(r'^(.+?)-([a-z0-9]{5,})-([a-z0-9]{4,})$', low)
    if m and any(c.isdigit() for c in m.group(2)):
        return m.group(1)
    if low[-1:].isdigit():
        return low.rsplit("-", 1)[0]
    return low


def _compute_network_overhead(trace_graph: dict) -> dict:
    """
    Compute per-service network overhead from trace graph.
    For each cross-service call (parent_service → child_service),
    overhead = parent_call_span_duration - child_span_duration.
    A large overhead (>500ms) indicates network_delay on the child service.
    Returns dict: service_base_name -> max overhead in microseconds.
    """
    overhead: dict = {}

    def _walk(node):
        raw = node.get("raw", {})
        parent_svc = _svc_base(str(raw.get("cmdb_id", raw.get("service_name", ""))))
        try:
            parent_dur = int(raw.get("duration", 0) or 0)
        except (ValueError, TypeError):
            parent_dur = 0

        for child in node.get("children", []):
            child_raw = child.get("raw", {})
            child_svc = _svc_base(str(child_raw.get("cmdb_id", child_raw.get("service_name", ""))))
            if not child_svc or child_svc == parent_svc:
                _walk(child)
                continue
            try:
                child_dur = int(child_raw.get("duration", 0) or 0)
            except (ValueError, TypeError):
                child_dur = 0
            net = parent_dur - child_dur
            if net > 0:
                if child_svc not in overhead or overhead[child_svc] < net:
                    overhead[child_svc] = net
            _walk(child)

    _walk(trace_graph)
    return overhead


def _collect_trace_services(trace_graph: dict) -> set:
    """Collect all unique service base names from the trace graph."""
    services = set()
    def _walk(node):
        raw = node.get("raw", {})
        svc = raw.get("cmdb_id", raw.get("service_name", ""))
        if svc:
            services.add(_svc_base(str(svc)))
        for child in node.get("children", []):
            _walk(child)
    _walk(trace_graph)
    return services


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_all(data_root: str = config.DATA_ROOT):
    error_file = os.path.join(data_root, "error_traces.txt")
    result_dir = os.path.join(data_root, config.RESULT_SUB_DIR)
    os.makedirs(result_dir, exist_ok=True)

    with open(error_file) as f:
        lines = f.readlines()

    total = len(lines) - 1
    for i, line in enumerate(lines[1:], start=1):
        parts = line.split()
        if len(parts) < 4:
            continue
        root_span_id = parts[3].strip()
        if not root_span_id:
            continue

        out_path = os.path.join(result_dir, f"conversation_trace_{i}.txt")
        if os.path.exists(out_path):
            print(f"[{i}/{total}] already done, skipping.")
            continue

        print(f"[{i}/{total}] span_id={root_span_id}")
        try:
            trace_graph       = build_trace_graph(root_span_id)
            trace_graph["error_trace_line"] = line.strip()
            result            = inspect_trace(trace_graph)
            with open(out_path, "w") as fw:
                json.dump(result, fw, ensure_ascii=False, indent=2)
            print(f"  root_causes[:3] = {result.get('root_causes', [])[:3]}")
        except Exception as exc:
            print(f"  [error] {exc}")


if __name__ == "__main__":
    run_all()
