"""Merge LLM layer judgments incrementally; the engine caches committed rules.

A submission is a delta.  Omitted fields keep their previous value, so a
CF-only round never wipes support and a support-only round never resurrects a
vetoed layer.  Support is trivalent, mirroring CF: ``present`` (R evidence),
``absent`` (confirmed no support, coverage + control required) and ``unknown``
(probed but unconfirmed). Confirmed absence and a CF veto close the layer;
``unknown`` maps to an unresolved, parked layer without satisfying Gate 1.
"""
from copy import deepcopy

from ..rules import controls, counterfactuals, predictions
from . import verify_counterfactual
from .check_observations import review_rows
from .worklist import layers_for
from .evidence_ids import expand, reviewed_for
from .observation_evidence import raw_fact

NAME = 'assess_layer'
CF_STATES = ('present', 'absent', 'unknown')
SUPPORT_STATES = ('present', 'absent', 'unknown')
LAYER_STATES = ('unsubmitted', 'candidate', 'unresolved', 'unsupported', 'excluded', 'skipped')
_LAYER_STATE_BY_SUPPORT = {
    'unsubmitted': 'unsubmitted',
    'present': 'candidate',
    'unknown': 'unresolved',
    'absent': 'unsupported',
}


def blank(layer, state='unsubmitted'):
    return {'layer': layer, 'state': state, 'support': [], 'contradictions': [],
            'controls': [], 'cf': [], 'cf_states': {}, 'veto_by': [],
            'support_rules': {}, 'supported_rules': [], 'cached_rules': [],
            'optional_rules': [], 'support_state': 'unsubmitted',
            'support_confirmed': False, 'parked': False, 'support_coverage_ids': [],
            'cf_gaps': [], 'gaps': [], 'auto_expanded': {},
            'expectation': '', 'explanation': '',
            'assessment_basis': 'llm_inference', 'validation': 'provenance_only'}


def _entries(value, field):
    if not isinstance(value, list):
        raise ValueError(f'{field} 必须为数组')
    result = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError(f'{field} 的每项须为 {{"evidence_id","rule_id","note"}} 对象')
        evidence_id, rule = item.get('evidence_id'), item.get('rule_id')
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            raise ValueError(f'{field} 缺少 evidence_id')
        if not isinstance(rule, str) or not rule.strip():
            raise ValueError(f'{field} 的 {evidence_id} 缺少 rule_id；必须标注所引用的规则')
        result.append({'evidence_id': evidence_id, 'rule_id': rule,
                       'note': item.get('note') if isinstance(item.get('note'), str) else ''})
    return result


def _ids(value, field):
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
        raise ValueError(f'{field} 必须为记录 ID 数组')
    return value


def _unique(entries, *keys):
    out, seen = [], set()
    for entry in entries:
        key = tuple(entry.get(k) for k in keys)
        if key in seen:
            continue
        seen.add(key)
        out.append(entry)
    return out


CF_REFERENCES = {'evidence_ids': 'cf_evidence', 'control_ids': 'cf_controls',
                 'coverage_evidence_ids': 'cf_coverage'}


def _cf_entry(agent, args, item, reviewed, review, expanded):
    layer, rule, state = args['layer'], item['rule_id'], item.get('state')
    if state not in CF_STATES:
        raise ValueError('cf.state 必须是 present、absent 或 unknown')

    references = {}
    new_rows = {}
    mapping = {}
    for field, review_field in CF_REFERENCES.items():
        ids = _ids(item.get(field), f'cf.{field}')
        if review is not None:
            rows = review_rows(agent.registry, ids, 1, f'cf.{field}')
            new_rows[review_field] = rows
            scope = reviewed | {row['evidence_id'] for row in rows}
        else:
            scope = reviewed
        references[field], resolved = expand(ids, scope, f'cf.{field}')
        mapping.update(resolved)
        for eid in references[field]:
            if eid not in scope:
                raise ValueError(f'cf.{field} 的 {eid} 未在本层复核')
            verified = verify_counterfactual.run(agent, {
                'layer': layer, 'role': 'counterfactual', 'evidence_id': eid,
                'rule_id': rule, 'expectation': args['expectation'],
                'explanation': item.get('explanation') or args['explanation']})
            if not verified['verified']:
                raise ValueError(f'cf.{field} 引用无效：{eid} / {rule}')

    gaps = []
    if state in ('present', 'absent') and not references['evidence_ids']:
        gaps.append('缺少签名观测引用')
    if state == 'absent' and not references['control_ids']:
        gaps.append('缺少匹配对照')
    if state == 'absent' and not references['coverage_evidence_ids']:
        gaps.append('缺少覆盖引用')
    explanation = item.get('explanation')
    explanation = explanation if isinstance(explanation, str) else ''
    if state == 'absent' and not gaps and not explanation.strip():
        raise ValueError('cf absent 必须说明签名为何没有出现以及覆盖范围')

    if review is not None:
        review['cf_rules'].append({'id': rule, 'description': agent.registry.rules[rule]['description']})
        for field, rows in new_rows.items():
            review[field].extend(rows)
    expanded.update(mapping)
    return {'rule_id': rule, 'state': state, **references, 'gaps': gaps,
            'explanation': explanation}


def _cf_entries(agent, args, reviewed, support, review, expanded):
    layer, value = args['layer'], args.get('cf', [])
    if not isinstance(value, list):
        return [], [{'code': 'cf_invalid', 'message': 'cf 必须为数组'}]
    allowed = set(counterfactuals(layer))
    result, errors = {}, []
    guard = getattr(agent, '_cf_guard', None)
    for index, item in enumerate(value, 1):
        rule = item.get('rule_id') if isinstance(item, dict) else None
        valid_rule = isinstance(rule, str) and rule in allowed
        try:
            if not isinstance(item, dict):
                raise ValueError('cf 的每项须为对象')
            if not valid_rule:
                raise ValueError(f'{rule} 不属于 {layer} 的 CF 规则')
            if rule in result:
                raise ValueError(f'CF 规则 {rule} 不能重复')
            entry = _cf_entry(agent, args, item, reviewed, review, expanded)
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({'code': 'cf_invalid', 'index': index, 'rule_id': rule, 'message': str(exc)})
            if valid_rule:
                result[rule] = {'rule_id': rule, 'state': 'unknown', 'evidence_ids': [],
                                'control_ids': [], 'coverage_evidence_ids': [],
                                'gaps': [str(exc)], 'explanation': ''}
            continue
        if entry['state'] == 'absent':
            problems = guard(support, entry) if guard else []
            errors.extend({**error, 'index': index, 'rule_id': rule} for error in problems)
            entry['gaps'].extend(error['message'] for error in problems)
            if problems:
                for field in CF_REFERENCES:
                    entry[field] = []
                entry['explanation'] = ''
            if entry['gaps']:
                entry['state'] = 'unknown'
        result[rule] = entry
    return result.values(), errors


def _merge_cf(prior, incoming):
    merged = {entry['rule_id']: deepcopy(entry) for entry in prior}
    ignored = []
    for entry in incoming:
        rule = entry['rule_id']
        old = merged.get(rule)
        if old is None:
            merged[rule] = entry
        elif old['state'] == 'present':
            if entry['state'] == 'present':
                old['evidence_ids'] = sorted(set(old['evidence_ids']) | set(entry['evidence_ids']))
                old['control_ids'] = sorted(set(old['control_ids']) | set(entry['control_ids']))
                old['coverage_evidence_ids'] = sorted(
                    set(old['coverage_evidence_ids']) | set(entry['coverage_evidence_ids']))
            else:
                ignored.append(rule)
        elif old['state'] == 'absent' and entry['state'] != 'absent':
            ignored.append(rule)  # a veto is monotone inside Stage 1
        else:
            merged[rule] = entry
    return [merged[rule] for rule in sorted(merged)], ignored


def support_state_for(prior, args):
    """Return the effective state and whether a previously recorded state wins."""
    prior_state = prior.get('support_state', 'unsubmitted')
    explicit = args.get('support_state')
    if args.get('support'):
        target = 'present'
    elif explicit is not None:
        if explicit not in SUPPORT_STATES:
            raise ValueError('support_state 必须是 present、absent 或 unknown')
        target = explicit
    elif 'support' in args:
        target = 'unknown'
    else:
        target = prior_state
    if prior_state == 'present' and target != 'present':
        return 'present', True
    if prior_state == 'absent' and target == 'unknown':
        return 'absent', True
    return target, False


def refresh(record):
    """Derive layer state and cached rules from its current evidence edges."""
    layer, support, cf = record['layer'], record['support'], record['cf']
    support_state = record['support_state']
    if support_state == 'present' and not support:
        support_state = 'unknown'
    if support_state == 'absent' and (not record['support_coverage_ids'] or not record['controls']):
        support_state = 'unknown'
    cf_states = {entry['rule_id']: entry['state'] for entry in cf}
    veto_by = sorted(rule for rule, state in cf_states.items() if state == 'absent')
    supported_rules = sorted({entry['rule_id'] for entry in support})
    state = 'excluded' if veto_by else _LAYER_STATE_BY_SUPPORT[support_state]
    optional_rules = ([rule for rule in predictions(layer) if rule not in supported_rules]
                      if state == 'candidate' or support_state == 'unknown' else [])
    return {**record, 'state': state, 'cf_states': cf_states, 'veto_by': veto_by,
            'support_rules': {rule: {'state': 'present', 'evidence_ids': sorted({
                entry['evidence_id'] for entry in support if entry['rule_id'] == rule})}
                for rule in supported_rules},
            'supported_rules': supported_rules, 'cached_rules': supported_rules,
            'optional_rules': optional_rules, 'support_state': support_state,
            'support_confirmed': support_state in ('present', 'absent'),
            'parked': state == 'unresolved',
            'weak_conflict': support_state == 'present' and bool(record['contradictions']),
            'support_at_veto': support_state == 'present' and state == 'excluded',
            'cf_gaps': [gap for entry in cf for gap in entry['gaps']]}


def run(agent, args, *, review=None):
    layer = args['layer']
    if layer not in layers_for(agent):
        raise ValueError('未知故障域')
    prior = deepcopy(agent.assessments.get(layer) or blank(layer))
    if prior.get('state') in ('excluded', 'skipped'):
        return {'layer': layer, **prior, 'ignored': 'layer_closed',
                'candidates': agent._candidates()}
    reviews, reviewed, reviewed_rules = reviewed_for(agent, layer)
    if not reviews:
        raise ValueError('先调用 submit_layer 提交该层（或先用 check_layer 复核）')

    support = _entries(args.get('support', []), 'support')
    contradictions = _entries(args.get('contradictions', []), 'contradictions')
    used_controls = _entries(args.get('controls', []), 'controls')
    for entries, value, allowed in ((support, 1, set(predictions(layer))),
                                     (contradictions, 0, set(predictions(layer))),
                                     (used_controls, None, set(controls(layer)))):
        for entry in entries:
            eid, rule = entry['evidence_id'], entry['rule_id']
            if rule not in allowed:
                raise ValueError(f'{rule} 不属于 {layer} 的 R/C 规则范围')
            if value is not None and rule not in reviewed_rules:
                raise ValueError(f'{rule} 未在该层 check 中复核；先复核对应规则')
            if eid not in reviewed or not raw_fact(agent.registry, eid, stage=1):
                valid = '、'.join(sorted(reviewed)[:8]) or '（无）'
                raise ValueError(f'只能引用已复核的 Stage 1 记录：{eid}；可引用示例：{valid}')
            if value is not None and (eid, value) not in agent.verified:
                raise ValueError(f'{eid} 未按所引规则完成来源核验')

    support_state, ignored = support_state_for(prior, args)
    merged_support = _unique(prior['support'] + support, 'evidence_id', 'rule_id')
    if support_state == 'present' and not merged_support:
        raise ValueError('support_state=present 必须附至少一条 R 支持证据')
    coverage = []
    if support_state == 'absent':
        coverage = _ids(args.get('support_coverage_ids', prior.get('support_coverage_ids', [])),
                        'support_coverage_ids')
    for eid in coverage:
        if eid not in reviewed or not raw_fact(agent.registry, eid, stage=1):
            raise ValueError(f'support_coverage_ids 只能引用已复核的 Stage 1 记录：{eid}')
        if (eid, 'coverage') not in agent.verified:
            raise ValueError(f'{eid} 未完成覆盖来源核验')

    merged_controls = _unique(prior.get('controls', []) + used_controls, 'evidence_id', 'rule_id')
    merged_contradictions = _unique(prior.get('contradictions', []) + contradictions,
                                    'evidence_id', 'rule_id')
    unknown = set(prior.get('unknown_rules', [])) | set(_ids(args.get('unknown_rules', []), 'unknown_rules'))
    if unknown - set(predictions(layer) + controls(layer)):
        raise ValueError('unknown_rules 只能包含该层的 R 或 C 规则；CF 请通过 cf 提交')
    unknown.difference_update(entry['rule_id']
                              for entry in merged_support + merged_contradictions + merged_controls)
    gaps = list(prior.get('gaps', []))
    if support_state == 'absent' and (not coverage or not merged_controls):
        support_state = 'unknown'
        gaps.append('support absent 缺少覆盖引用或匹配对照；降级为 unknown（暂时没找到）')

    expanded = {**prior.get('auto_expanded', {}), **(args.get('_auto_expanded') or {})}
    cf_entries, cf_errors = _cf_entries(agent, args, reviewed, merged_support, review, expanded)
    cf, ignored_cf = _merge_cf(prior.get('cf', []), cf_entries)
    record = refresh({
        'layer': layer, 'support': merged_support, 'support_state': support_state,
        'contradictions': merged_contradictions, 'controls': merged_controls,
        'unknown_rules': sorted(unknown),
        'cf': cf, 'support_coverage_ids': coverage,
        'gaps': list(dict.fromkeys(
            gaps + ([f'已忽略已闭合规则的重提：{", ".join(ignored_cf)}'] if ignored_cf else [])
            + (['已忽略对 present support 的撤销'] if ignored else []))),
        'auto_expanded': expanded,
        'expectation': args.get('expectation') or prior.get('expectation', ''),
        'explanation': args.get('explanation') or prior.get('explanation', ''),
        'assessment_basis': 'llm_inference', 'validation': 'provenance_only',
    })
    if prior.get('state') == 'excluded':
        record['state'] = 'excluded'
        record['veto_by'] = prior.get('veto_by', veto_by)
    agent.assessments[layer] = record
    return {'layer': layer, **record, 'cf_errors': cf_errors, 'candidates': agent._candidates()}
