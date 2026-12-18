"""Submit one layer delta: provenance review and ledger commit in one call.

This is the LLM-facing Stage-1 entry point.  ``check_layer`` only records a
review; this tool performs the same completeness review internally and then
merges the delta through ``process_response``.  A tool-call round can therefore
advance the ledger directly, without spending a separate tool-free turn on a
JSON submission.
"""
from ..utils import assess_layer, worklist
from ..utils.check_observations import cf_review_gaps, check
from ..utils.finish_diagnosis import ValidationErrors
from ..utils.process_response import run as process_response

NAME = 'submit_layer'
DESCRIPTION = ('提交一个故障层的增量判断：内部完成来源核验、规则复核并合并到 ledger。'
               'CF 核查失败时保留已核验的支持，并在 cf_errors 或 cf_gaps 中反馈。'
               '每次调用只提交一个层；同一轮可多次调用以推进多个层。')

ENTRY = {'type': 'object',
         'properties': {
             'evidence_id': {'type': 'string'},
             'rule_id': {'type': 'string'},
             'note': {'type': 'string'}},
         'required': ['evidence_id', 'rule_id'],
         'additionalProperties': False}
CF_ENTRY = {'type': 'object',
            'properties': {
                'rule_id': {'type': 'string'},
                'state': {'type': 'string', 'enum': ['present', 'absent', 'unknown']},
                'evidence_ids': {'type': 'array', 'items': {'type': 'string'}},
                'control_ids': {'type': 'array', 'items': {'type': 'string'}},
                'coverage_evidence_ids': {'type': 'array', 'items': {'type': 'string'}},
                'explanation': {'type': 'string'}},
            'required': ['rule_id', 'state'],
            'additionalProperties': False}
PARAMETERS = {
    'layer': {'type': 'string'},
    'hypothesis': {'type': 'string'},
    'expectation': {'type': 'string'},
    'support': {'type': 'array', 'items': ENTRY},
    'contradictions': {'type': 'array', 'items': ENTRY},
    'controls': {'type': 'array', 'items': ENTRY},
    'cf': {'type': 'array', 'items': CF_ENTRY},
    'support_state': {'type': 'string', 'enum': ['present', 'absent', 'unknown']},
    'support_coverage_ids': {'type': 'array', 'items': {'type': 'string'},
                             'description': '仅用于 support_state=absent，填写覆盖范围的原始记录 ID'},
    'unknown_rules': {'type': 'array', 'items': {'type': 'string'},
                      'description': '已经核查但证据仍不足以判断的本层 R 或 C 规则 ID'},
    'explanation': {'type': 'string'},
    'stage1_complete': {'type': 'boolean'},
}
DELTA_FIELDS = ('layer', 'support', 'contradictions', 'controls', 'cf', 'support_state',
                'support_coverage_ids', 'unknown_rules', 'expectation', 'explanation')


def _objects(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _field(entries, name):
    return [entry[name] for entry in entries
            if isinstance(entry.get(name), str) and entry[name].strip()]


def _unique(values):
    return list(dict.fromkeys(values))


def _review_arguments(arguments, prior):
    """Review R and C first so a CF citation cannot block the base review."""
    support = _objects(arguments.get('support'))
    contradictions = _objects(arguments.get('contradictions'))
    controls = _objects(arguments.get('controls'))
    evidence = support + contradictions + controls
    coverage = arguments.get('support_coverage_ids', [])
    if assess_layer.support_state_for(prior, arguments)[0] != 'absent':
        coverage = []
    return {
        'layer': arguments.get('layer'),
        'hypothesis': arguments.get('hypothesis', ''),
        'expectation': arguments.get('expectation', ''),
        'rule_ids': _unique(_field(support + contradictions, 'rule_id')),
        'evidence_ids': _unique(_field(evidence, 'evidence_id')),
        'control_ids': _unique(_field(controls, 'evidence_id')),
        'support_coverage_ids': coverage,
    }


def _failure(agent, layer, message, code='layer_delta_invalid', review=None):
    return {'committed': False, 'layer': layer,
            'errors': [{'code': code, 'message': message}],
            'review_gaps': (review or {}).get('gaps', []),
            'worklist': worklist.summary(agent),
            'rounds_remaining': agent.max_rounds - len(agent.history)}


def run(agent, arguments, stage):
    layer = arguments.get('layer')
    if stage != 1:
        return _failure(agent, layer,
                        'submit_layer 只在 Stage 1 可用；Stage 2 请使用 submit_diagnosis')
    if layer not in worklist.layers_for(agent):
        return _failure(agent, layer, 'layer 必须来自规则注册表')
    if not any(key in arguments for key in
               ('support', 'support_state', 'contradictions', 'controls', 'cf',
               'support_coverage_ids', 'unknown_rules', 'stage1_complete')):
        return _failure(agent, layer,
                        '提交至少需要 support/support_state/cf 等字段之一；'
                        '未评估层写 support: []')
    try:
        prior = agent.assessments.get(layer) or {}
        review = check(agent.registry, layer, _review_arguments(arguments, prior), stage)
    except (ValueError, TypeError, KeyError) as exc:
        return _failure(agent, layer, str(exc), code='review_invalid')
    delta = {key: arguments[key] for key in DELTA_FIELDS if key in arguments}
    payload = {'assessments': [delta]}
    if 'stage1_complete' in arguments:
        payload['stage1_complete'] = arguments['stage1_complete']
    initial_cf_gaps = cf_review_gaps(review)
    try:
        result = process_response(agent, payload, review=review)
    except ValidationErrors as exc:
        failure = _failure(agent, layer, exc.errors[0].get('message', '提交校验失败'),
                           review=review)
        failure['errors'] = exc.errors
        return failure
    except (ValueError, TypeError, KeyError) as exc:
        return _failure(agent, layer, str(exc), review=review)
    review['gaps'] = [gap for gap in review['gaps'] if gap not in initial_cf_gaps] + cf_review_gaps(review)
    round_no = len(agent.history)
    update = next((item for item in result.get('assessments', [])
                   if item.get('layer') == layer), {})
    if result.get('pruning'):
        event = {'round': round_no, **result['pruning']}
        agent.pruning_log.append(event)
        agent._emit('prune', event)
    if result.get('transition'):
        agent.stage_two_round = round_no
        agent._emit('stage_transition', {'round': round_no, **result['transition']})
    ignored = update.get('ignored')
    if not ignored:
        agent.committed = True
        agent.stage_one_commits += 1
        agent.last_commit_round = round_no
    return {
        'committed': not ignored, 'layer': layer,
        'ignored': ignored,
        'state': update.get('state'),
        'support_state': update.get('support_state'),
        'support_confirmed': update.get('support_confirmed'),
        'parked': update.get('parked'),
        'cached_rules': update.get('cached_rules', []),
        'optional_rules': update.get('optional_rules', []),
        'cf_states': update.get('cf_states', {}),
        'veto_by': update.get('veto_by', []),
        'cf_errors': update.get('cf_errors', []),
        'cf_gaps': update.get('cf_gaps', []),
        'gaps': update.get('gaps', []),
        'review_gaps': review.get('gaps', []),
        'pruning': result.get('pruning'),
        'worklist': result.get('worklist'),
        'ledger': result.get('ledger'),
        'candidates': result.get('candidates'),
        'transition': result.get('transition'),
        'next': result.get('next'),
        'rounds_remaining': agent.max_rounds - round_no,
    }
