"""Internal workflow utility: finish_diagnosis."""
import json

from ..rules import BOUNDARY_TYPES, TYPES
from . import worklist
from .observation_evidence import raw_fact

NAME = "finish_diagnosis"


class ValidationErrors(ValueError):
    """All failures from one submission, so the model can correct them at once."""

    def __init__(self, errors):
        self.errors = errors
        super().__init__(json.dumps(errors, ensure_ascii=False))


def _error(code, message, **details):
    return {'code': code, 'message': message, **details}


def _evidence_stage(registry, eid):
    return registry.evidence.get(eid, {}).get('stage')


def _layer_sets(agent):
    layers = worklist.layers_for(agent)
    records = {layer: (agent.assessments.get(layer) or {}) for layer in layers}
    states = {layer: records[layer].get('state', 'unassessed') for layer in layers}
    candidates = worklist.candidates(agent.assessments, layers)
    excluded = [layer for layer in layers if states[layer] == 'excluded']
    unsupported = [layer for layer in layers if states[layer] == 'unsupported']
    parked = [layer for layer in layers if records[layer].get('parked')]
    skipped = [layer for layer in layers if states[layer] == 'skipped']
    return candidates, excluded, unsupported, states, parked, skipped


def _unexplained_reason(states):
    if not states:
        return 'Unassessed'
    values = ['unsupported' if state in (None, 'unassessed', 'skipped') else state
              for state in states.values()]
    if all(state == 'excluded' for state in values):
        return 'OutOfTaxonomy'
    if all(state in ('unsupported', 'unresolved') for state in values):
        return 'InsufficientSupport'
    return 'Mixed'


def _ranking_basis(agent, args, candidates):
    basis = args.get('ranking_basis') or {}
    gaps, control_ids = [], []
    if not isinstance(basis, dict):
        gaps.append('ranking_basis 必须为对象')
        basis = {}
    control_ids = basis.get('control_evidence_ids', [])
    if not isinstance(control_ids, list) or any(not isinstance(eid, str) for eid in control_ids):
        gaps.append('ranking_basis.control_evidence_ids 必须为记录 ID 数组')
        control_ids = []
    unknown = [eid for eid in control_ids if not raw_fact(agent.registry, eid)]
    if unknown:
        gaps.append('ranking_basis 引用了未读取的对照记录')
    if len(candidates) > 1 and not control_ids:
        gaps.append('多个候选但未引用 C 对照；排序可信度未由对照加强')
    return {'control_evidence_ids': [eid for eid in control_ids if eid not in unknown],
            'explanation': basis.get('explanation') if isinstance(basis.get('explanation'), str) else '',
            'gaps': gaps}


def run(agent, args, *, fallback_candidates=None):
    errors, validated = [], []
    strict, excluded, unsupported, states, parked, skipped = _layer_sets(agent)
    graph = getattr(agent, 'verify_candidate_worklist', False)
    fallback = fallback_candidates is not None
    if graph and not fallback:
        strict = agent._strict_candidates()
    candidates = fallback_candidates if fallback else strict
    evidence_stage = None if fallback or graph else 2
    evidence_source = '已读取的原始记录' if evidence_stage is None else '第二阶段原始记录'
    observations = agent._graph().observations if graph else None

    def evidence_exists(eid, stage):
        return raw_fact(agent.registry, eid, stage=stage) and (not graph or eid in observations)

    order_field = getattr(agent.registry, 'order_field', 'layer_order')
    types = getattr(agent.registry, 'types', TYPES)
    order = args.get(order_field)
    if not isinstance(order, list) or any(not isinstance(x, str) for x in order):
        errors.append(_error(f'{order_field}_type', f'{order_field} 必须为名称数组',
                             field=order_field, candidates=candidates))
        order = []
    elif len(set(order)) != len(order):
        errors.append(_error(f'{order_field}_duplicate', f'{order_field} 不能包含重复项',
                             field=order_field, **{order_field: order}))
    not_candidate = [x for x in order if x not in candidates]
    if not_candidate:
        errors.append(_error(
            f'{order_field}_not_candidate', f'{order_field} 只能包含本次诊断的候选',
            field=order_field, layers=not_candidate, candidates=candidates,
            excluded_layers=excluded, unsupported_layers=unsupported, parked_layers=parked))
    if graph and not fallback:
        missing = [layer for layer in candidates if layer not in order]
        if missing:
            errors.append(_error(f'{order_field}_incomplete', f'{order_field} 须包含全部 Stage 1 候选',
                                 missing=missing))

    diagnoses = args.get('diagnoses', [] if order_field == 'service_order' else None)
    if not isinstance(diagnoses, list):
        errors.append(_error('diagnoses_type', 'diagnoses 必须为数组', field='diagnoses'))
        diagnoses = []
    seen, submitted_types = set(), set()
    for index, diagnosis in enumerate(diagnoses):
        prefix = {'diagnosis_index': index}
        if not isinstance(diagnosis, dict):
            errors.append(_error('diagnosis_type', '每条 diagnosis 必须为对象', **prefix))
            continue
        layer, kind = diagnosis.get('layer'), diagnosis.get('fault_type')
        key = f'{layer}/{kind}'
        prefix.update({'diagnosis': key, 'layer': layer, 'fault_type': kind})
        if not isinstance(layer, str) or layer not in candidates:
            errors.append(_error('diagnosis_layer', '诊断层必须来自本次诊断的候选',
                                 candidates=candidates, layer_order=order, **prefix))
        elif layer not in order:
            errors.append(_error('diagnosis_layer_order', '诊断层必须出现在 layer_order 中',
                                 candidates=candidates, layer_order=order, **prefix))
        allowed_types = types.get(layer, ()) if isinstance(layer, str) else ()
        if not isinstance(kind, str) or kind not in allowed_types:
            errors.append(_error('diagnosis_type_unknown', '类型必须来自该候选层的已知类型',
                                 allowed_types=list(allowed_types), **prefix))
        else:
            submitted_types.add((layer, kind))
        if key in seen:
            errors.append(_error('diagnosis_duplicate', '同一 layer/fault_type 不能重复', **prefix))
        seen.add(key)
        ids = diagnosis.get('evidence_ids')
        if not isinstance(ids, list) or not ids or any(not isinstance(eid, str) for eid in ids):
            errors.append(_error('evidence_ids', '诊断需引用非空 evidence_ids 数组',
                                 actual_stage=agent.stage, **prefix))
            ids = []
        absent = [eid for eid in ids
                  if eid not in agent.registry.evidence and eid not in agent.registry.mechanisms]
        if absent:
            errors.append(_error('evidence_unknown', '诊断引用了不存在的证据 ID',
                                 evidence_ids=absent, actual_stage=agent.stage, **prefix))
        raw_ids = [eid for eid in ids if evidence_exists(eid, evidence_stage)]
        staged_out = [eid for eid in ids if eid not in absent and eid not in raw_ids]
        if graph and staged_out:
            errors.append(_error('evidence_not_in_graph', '引用须为证据图中带来源的已读原始记录',
                                 field='evidence_ids', evidence_ids=staged_out, **prefix))
        if not graph and not raw_ids:
            errors.append(_error(
                'evidence_stage', f'细分类须至少引用一条{evidence_source}（类型判别签名）',
                evidence_ids=ids, actual_stage=agent.stage,
                evidence_stages={eid: _evidence_stage(agent.registry, eid) for eid in ids}, **prefix))
        if not graph and staged_out:
            errors.append(_error(
                'evidence_stage_mixed',
                '以下引用不是已读取的原始记录' if fallback else
                '以下引用不是第二阶段原始记录；Stage 1 记录请移到 corroboration_evidence_ids',
                evidence_ids=staged_out,
                evidence_stages={eid: _evidence_stage(agent.registry, eid) for eid in staged_out}, **prefix))
        corroboration = diagnosis.get('corroboration_evidence_ids', [])
        if not isinstance(corroboration, list) or any(not isinstance(eid, str) for eid in corroboration):
            errors.append(_error('corroboration_ids',
                                 'corroboration_evidence_ids 必须为记录 ID 数组',
                                 field='corroboration_evidence_ids', **prefix))
            corroboration = []
        corr_absent = [eid for eid in corroboration
                       if eid not in agent.registry.evidence and eid not in agent.registry.mechanisms]
        if corr_absent:
            errors.append(_error('corroboration_unknown',
                                 'corroboration 引用了不存在的证据 ID',
                                 evidence_ids=corr_absent, **prefix))
        corr_staged = [eid for eid in corroboration if eid not in corr_absent
                       and not evidence_exists(eid, None if fallback or graph else 1)]
        if corr_staged:
            errors.append(_error('evidence_not_in_graph' if graph else 'corroboration_stage',
                                 '旁证须为证据图中带来源的已读原始记录' if graph else
                                 'corroboration_evidence_ids 只接受已读取的原始记录' if fallback else
                                 'corroboration_evidence_ids 只接受 Stage 1 原始记录',
                                 field='corroboration_evidence_ids', evidence_ids=corr_staged,
                                 actual_stage=agent.stage,
                                 evidence_stages={eid: _evidence_stage(agent.registry, eid)
                                                  for eid in corr_staged}, **prefix))
        explanation = diagnosis.get('explanation')
        if (graph or raw_ids) and (not isinstance(explanation, str) or not explanation.strip()):
            errors.append(_error('explanation', '须提供基于所引用观测的简短解释',
                                 evidence_ids=raw_ids, **prefix))
        if graph and 'boundary_evidence_ids' in diagnosis:
            boundary = diagnosis['boundary_evidence_ids']
            if not isinstance(boundary, list) or any(not isinstance(eid, str)
                                                    or not evidence_exists(eid, None) for eid in boundary):
                errors.append(_error('evidence_not_in_graph', '边界引用须为证据图中带来源的已读原始记录',
                                     field='boundary_evidence_ids', **prefix))
        elif not graph and isinstance(kind, str) and kind in BOUNDARY_TYPES:
            boundary = diagnosis.get('boundary_evidence_ids')
            if not isinstance(boundary, list) or not boundary:
                errors.append(_error(
                    'boundary_missing', '该类型区分请求丢弃与响应丢弃，须引用 compare_presence 的跨端对照',
                    field='boundary_evidence_ids', actual_stage=agent.stage, **prefix))
                boundary = []
            for eid in boundary:
                fact = raw_fact(agent.registry, eid, stage=evidence_stage) if isinstance(eid, str) else None
                if not fact or fact.get('tool') != 'compare_presence':
                    errors.append(_error(
                        'boundary_evidence', 'boundary_evidence_ids 须引用 compare_presence 的' + evidence_source,
                        evidence_id=eid, tool=fact.get('tool') if fact else None,
                        actual_stage=agent.stage, **prefix))
        if all(e.get('diagnosis') != key for e in errors):
            validated.append({**diagnosis, 'corroboration_evidence_ids': corroboration,
                              'basis': 'llm_inference', 'validation': 'provenance_only'})

    if graph and not fallback:
        missing = [{'layer': layer, 'fault_type': kind} for layer in candidates
                   for kind in types.get(layer, ()) if (layer, kind) not in submitted_types]
        if missing:
            errors.append(_error('diagnoses_incomplete', '须在一次提交中覆盖全部候选层的全部类型', missing=missing))
    if graph and isinstance(args.get('ranking_basis'), dict):
        controls = args['ranking_basis'].get('control_evidence_ids', [])
        if isinstance(controls, list):
            missing = [eid for eid in controls if not isinstance(eid, str) or not evidence_exists(eid, None)]
            if missing:
                errors.append(_error('evidence_not_in_graph', '排序证据须为证据图中带来源的已读原始记录',
                                     field='ranking_basis.control_evidence_ids', evidence_ids=missing))
    if errors and (not fallback or any('diagnosis_index' not in error for error in errors)):
        raise ValidationErrors(errors)
    basis = _ranking_basis(agent, args, candidates)
    if validated:
        status = 'Explained'
    elif order:
        status = 'Partial'
    else:
        status = 'Unexplained'
    reason = None
    if not order:
        reason = 'CandidatesUnranked' if strict else _unexplained_reason(states)
    agent.final = {order_field: order, "diagnoses": validated,
                   "fault_order": [f"{d['layer'].lower()}_{d['fault_type']}" for d in validated],
                   "ranking_basis": basis,
                   "explanation": args.get("explanation"),
                   "diagnostic_status": status, "unexplained_reason": reason,
                   "candidate_layers": strict, "excluded_layers": excluded,
                   "unsupported_layers": unsupported,
                   "parked_layers": parked, "skipped_layers": skipped,
                   "ranking_gaps": basis['gaps']}
    if fallback:
        agent.final.update(fallback_candidates=candidates, salvaged=True,
                           salvage_reason='round_budget_exhausted', validation_errors=errors)
    return agent.final


def budget_ranking(agent, payload, candidates):
    """Keep usable entries from the extra ranking-only submission."""
    def ranking(values, labels):
        if not isinstance(values, list):
            return []
        return list(dict.fromkeys(labels[key] for value in values
                                  if isinstance(value, str)
                                  and (key := value.strip().casefold()) in labels))

    order_field = agent.registry.order_field
    order = ranking(payload.get(order_field), {layer.casefold(): layer for layer in candidates})
    labels = {}
    for layer in candidates:
        for kind in agent.registry.types.get(layer, ()):
            label = f"{layer.lower()}_{kind}"
            labels.update({label.casefold(): (layer, kind), f"{layer}:{kind}".casefold(): (layer, kind)})
    faults = payload.get("fault_order")
    if not isinstance(faults, list) and isinstance(payload.get("diagnoses"), list):
        faults = [f"{item.get('layer')}:{item.get('fault_type')}" for item in payload["diagnoses"]
                  if isinstance(item, dict)]
    faults = ranking(faults, labels)
    if not (order or faults):
        return None

    _, excluded, unsupported, _, parked, skipped = _layer_sets(agent)
    agent.final = {order_field: order,
                   "fault_order": [f"{layer.lower()}_{kind}" for layer, kind in faults],
                   "diagnoses": [{"layer": layer, "fault_type": kind} for layer, kind in faults],
                   "diagnostic_status": "Partial", "candidate_layers": agent._strict_candidates(),
                   "excluded_layers": excluded, "unsupported_layers": unsupported,
                   "parked_layers": parked, "skipped_layers": skipped,
                   "fallback_candidates": candidates, "fallback_round": agent.round_no,
                   "salvaged": True, "salvage_reason": "round_budget_exhausted"}
    return agent.final


def salvage(agent, payload):
    """Keep the last submitted ordering when the round budget runs out.

    Only structurally valid pieces are kept: the last known-layer ordering and
    diagnoses that cite Stage-2 records and have an explanation.  The termination
    stays round_budget_exhausted; `salvaged` marks the relaxed validation.
    """
    order_field = getattr(agent.registry, 'order_field', 'layer_order')
    layers = worklist.layers_for(agent)
    types = getattr(agent.registry, 'types', TYPES)
    order = []
    for layer in payload.get(order_field) or []:
        if isinstance(layer, str) and layer in layers and layer not in order:
            order.append(layer)
    validated, seen = [], set()
    for diagnosis in payload.get('diagnoses') or []:
        if not isinstance(diagnosis, dict):
            continue
        layer, kind = diagnosis.get('layer'), diagnosis.get('fault_type')
        key = f'{layer}/{kind}'
        if layer not in order or kind not in types.get(layer, ()) or key in seen:
            continue
        ids = diagnosis.get('evidence_ids')
        if not isinstance(ids, list) or not ids or any(not isinstance(eid, str) for eid in ids):
            continue
        if any(eid not in agent.registry.evidence and eid not in agent.registry.mechanisms for eid in ids):
            continue
        if not any(raw_fact(agent.registry, eid, stage=2) for eid in ids):
            continue
        if not isinstance(diagnosis.get('explanation'), str) or not diagnosis['explanation'].strip():
            continue
        seen.add(key)
        validated.append({**diagnosis, 'basis': 'llm_inference', 'validation': 'provenance_only'})
    return {order_field: order, "diagnoses": validated,
            "fault_order": [f"{d['layer'].lower()}_{d['fault_type']}" for d in validated],
            "explanation": payload.get('explanation'),
            "diagnostic_status": "Partial" if order or validated else "Unexplained",
            "salvaged": True, "salvage_reason": "round_budget_exhausted"}
