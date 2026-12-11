"""Evidence-conditioned layer and fault-type diagnosis for MDOC and MAR."""
import json

from experiments.microcearcl.rules import (
    BOUNDARY_TYPES, LAYER_NAMES, LAYERS, TYPES, counterfactuals, matrix, predictions, type_signature,
)

from .microcearcl_fault_evidence import collect, json_size


def layer_assessments(payload, observations):
    layers = {layer: {"support_state": "unknown", "evidence_ids": [], "explanation": ""}
              for layer in LAYERS}
    assessments = payload.get("assessments")
    for item in assessments if isinstance(assessments, list) else []:
        if not isinstance(item, dict) or not isinstance(layer := item.get("layer"), str) or layer not in layers:
            continue
        state = item.get("state")
        ids = citations(item, observations[layer])
        rules = item.get("rule_ids")
        allowed_rules = predictions(layer) if state == "supported" else counterfactuals(layer)
        if (state not in ("supported", "contradicted") or not ids or not isinstance(rules, list)
                or not rules or any(rule not in allowed_rules for rule in rules)):
            continue
        layers[layer] = {"support_state": "present" if state == "supported" else "absent",
                         "state": "supported" if state == "supported" else "excluded",
                         "evidence_ids": ids, "rule_ids": list(dict.fromkeys(rules)),
                         "explanation": item.get("explanation", "")}
    ranked = payload.get("layer_order")
    ranked = ranked if isinstance(ranked, list) else []
    order = list(dict.fromkeys(layer for layer in ranked if isinstance(layer, str)
                               and layers.get(layer, {}).get("support_state") == "present"))
    return layers, order


def citations(item, observations):
    allowed = {row["id"] for row in observations}
    ids = item.get("evidence_ids")
    if not isinstance(ids, list) or not all(isinstance(eid, str) and eid in allowed for eid in ids):
        return []
    return list(dict.fromkeys(ids))


def type_diagnoses(payload, observations, order):
    diagnoses, seen = [], set()
    entries = payload.get("diagnoses")
    for item in entries if isinstance(entries, list) else []:
        if not isinstance(item, dict):
            continue
        layer, kind = item.get("layer"), item.get("fault_type")
        if layer not in order or kind not in TYPES[layer] or (layer, kind) in seen:
            continue
        ids = citations(item, observations[layer])
        explanation = item.get("explanation")
        if not ids or not isinstance(explanation, str) or not explanation.strip():
            continue
        boundary = [row["id"] for row in observations[layer]
                    if row["id"] in ids and row["channel"] == "boundary"]
        if kind in BOUNDARY_TYPES and not boundary:
            continue
        seen.add((layer, kind))
        diagnoses.append({"layer": layer, "fault_type": kind, "evidence_ids": ids,
                          "boundary_evidence_ids": boundary, "explanation": explanation})
    return diagnoses


def diagnose_domains(telemetry, session, ranked_services, native_diagnosis):
    """Review every fault domain, then refine supported candidates into types."""
    hints = ranked_services[:8]
    native_hint = (json.dumps(native_diagnosis, ensure_ascii=False)[:session.context_budget // 8]
                   if native_diagnosis else "")
    context = {"service_hints": hints, "native_diagnosis_hint": native_hint}
    observations = collect(telemetry, hints, session.context_budget - json_size(context) - 180)
    context["layer_observations"] = observations
    layer_prompt = (
        '逐层判断最初发生故障的边界，检查 R 支持条件、CF 必要条件和可用的 C 对照。'
        '原生服务诊断只作为线索。所有层均需判断，包括跨区域和跨服务的共因。'
        '相同的 504 可能来自请求阶段、服务处理、响应阶段或上游依赖。'
        '按同请求的调用方、目标执行、响应和接收阶段区分。'
        '区偏好和降级记录只描述路由；跨区故障需要跨区异常及可比较的同区观测。'
        '模型状态码必须确认来自外部模型边界。重试记录可用于区分正常重试和重复执行。'
        '缺失和纯症状记为 unknown。contradicted 需要明确反证或有效覆盖下的对照。'
        'supported 和 contradicted 都须引用同层真实记录 ID，分别注明 R 和 CF 判据 ID。'
        '输出受支持层级的降序排名，允许空数组。\n'
        'JSON 格式为 {"assessments":[{"layer":"F0","state":"supported|unknown|contradicted",'
        '"rule_ids":[],"evidence_ids":[],"explanation":"..."}],"layer_order":[]}.\n'
        f'层级定义 {json.dumps(LAYER_NAMES, ensure_ascii=False)}\n'
        f'判据 {json.dumps(matrix(), ensure_ascii=False)}')
    layer_payload = session.ask("fault_layer_assessment", layer_prompt, context)
    layers, order = layer_assessments(layer_payload, observations)
    schema_ok = all(isinstance(layer_payload.get(key), list) for key in ("assessments", "layer_order"))
    termination = "completed" if schema_ok else "invalid_diagnosis"
    excluded = [key for key, value in layers.items() if value.get("state") == "excluded"]
    unsupported = [key for key, value in layers.items() if value["support_state"] == "unknown"]

    types = {}
    for layer in order:
        types[layer] = {kind: type_signature(layer, kind) for kind in TYPES[layer]}
    type_payload, diagnoses = {}, []
    if schema_ok and types:
        type_prompt = (
            '在已排序且受支持的故障层级内判断故障类型，按置信度降序。'
            '对照同层类型的机制和典型现象。'
            '入口 503、仍到达目标的处理变慢、请求未到达和目标已执行但调用方收不到响应是不同机制。'
            '请求丢弃和响应丢弃必须引用同请求边界对照（channel=boundary），'
            '目标侧缺记录要结合日志覆盖或同时段可比请求判断。'
            '模型认证与配额要核对模型边界及分别对应的错误。'
            '同一任务中的重复执行需区分正常重试，截断需结合原始和接收结果判读。'
            '证据仅支持层级时保留层级，允许不提交类型。每个类型须引用同层观测 ID。\n'
            'JSON 格式为 {"diagnoses":[{"layer":"F1","fault_type":"slow",'
            '"evidence_ids":[],"explanation":"..."}]}.\n'
            f'候选类型 {json.dumps(types, ensure_ascii=False)}')
        type_payload = session.ask(
            "fault_type_diagnosis", type_prompt,
            {"layer_order": order, "layer_observations": {layer: observations[layer] for layer in order}},
            optional=True)
        if type_payload is None:
            termination = "round_budget_exhausted"
        elif not isinstance(type_payload.get("diagnoses"), list):
            termination = "invalid_diagnosis"
        else:
            diagnoses = type_diagnoses(type_payload, observations, order)

    diagnostic_status = "Explained" if diagnoses else "Partial" if order else "Unexplained"
    reason = None
    if not order:
        reason = ("OutOfTaxonomy" if len(excluded) == len(LAYERS) else
                  "CandidatesUnranked" if any(value["support_state"] == "present" for value in layers.values())
                  else "InsufficientSupport")
    diagnosis = {"layer_order": order, "fault_order": [f"{item['layer'].lower()}_{item['fault_type']}"
                                                      for item in diagnoses],
                 "diagnoses": diagnoses, "diagnostic_status": diagnostic_status, "unexplained_reason": reason}
    return {"diagnosis": diagnosis, "layers": layers, "candidate_layers": order,
            "excluded_layers": excluded, "unsupported_layers": unsupported,
            "fault_domain_evidence": observations,
            "fault_domain_responses": {"layers": layer_payload, "types": type_payload},
            "termination": termination}
