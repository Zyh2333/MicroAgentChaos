"""Required and optional work derived from the incremental layer ledger."""
from ..rules import LAYERS, controls, counterfactuals, predictions

REQUIRED_READERS = ('read_metrics', 'read_logs', 'read_execution_graph')
SERVICE_REQUIRED_READERS = ('read_metrics', 'read_traces')
# Unresolved layers remain optional, like previously parked unsupported layers.
NONBLOCKING_STATES = ('excluded', 'unsupported', 'skipped', 'unresolved')


def record(assessments, layer):
    return assessments.get(layer) or {}


def layers_for(agent):
    return getattr(getattr(agent, 'registry', None), 'layers', LAYERS)


def readers_for(agent):
    if getattr(agent.registry, 'service_level', False):
        return SERVICE_REQUIRED_READERS
    return REQUIRED_READERS


def candidates(assessments, layers=LAYERS):
    return [layer for layer in layers
            if record(assessments, layer).get('state') == 'candidate']


def visible_candidates(assessments, layers=LAYERS):
    """Unassessed layers stay visible so a backend failure does not hide them."""
    return [layer for layer in layers
            if record(assessments, layer).get('state') in (None, 'unsubmitted', 'candidate')]


def parked(assessments, layers=LAYERS):
    return [layer for layer in layers if record(assessments, layer).get('parked')]


def skipped(assessments, layers=LAYERS):
    return [layer for layer in layers
            if record(assessments, layer).get('state') == 'skipped']


def readers_done(agent):
    return set(readers_for(agent)) <= set(agent.registry.calls)


def required(assessments, skip_unsubmitted=False, *, layers=LAYERS, verify_rules=False):
    """Work items that must be decided before Stage 2."""
    items = []
    for layer in layers:
        current = record(assessments, layer)
        state = current.get('state')
        if state in NONBLOCKING_STATES:
            continue
        if state in (None, 'unsubmitted'):
            if not skip_unsubmitted:
                items.append({'layer': layer, 'kind': 'support',
                              'rules': list(predictions(layer))})
            continue
        if verify_rules:
            unknown = set(current.get('unknown_rules', ()))
            reviewed_r = unknown | {entry['rule_id'] for field in ('support', 'contradictions')
                                    for entry in current.get(field, ())}
            open_r = [rule for rule in predictions(layer) if rule not in reviewed_r]
            if open_r:
                items.append({'layer': layer, 'kind': 'support', 'rules': open_r})
        open_cf = [rule for rule in counterfactuals(layer)
                   if rule not in current.get('cf_states', {})]
        if open_cf:
            items.append({'layer': layer, 'kind': 'cf', 'rules': open_cf})
        if verify_rules:
            reviewed_c = unknown | {entry['rule_id'] for entry in current.get('controls', ())}
            open_c = [rule for rule in controls(layer) if rule not in reviewed_c]
            if open_c:
                items.append({'layer': layer, 'kind': 'control', 'rules': open_c})
    return items


def required_for(agent, complete=False):
    verify_rules = getattr(agent, 'verify_candidate_worklist', False)
    items = required(agent.assessments, skip_unsubmitted=complete and not verify_rules,
                     layers=layers_for(agent), verify_rules=verify_rules)
    questions = getattr(agent, 'questions', None)
    if questions is not None and agent.stage == 1 and (pending := questions.pending()):
        pending_ids = set(pending)
        items.append({
            'kind': 'expectations',
            'question_ids': [qid for qid in questions.visible_question_ids if qid in pending_ids],
            'pending_count': len(pending),
            'action': '根据 graph.questions 的共有和独有证据包判断哪一侧缺少区分证据。用 hypotheses 提交 '
                      'question_id、observable 和 expectations，分别填写预期出现（present）或缺失（absent）。'
                      '预期不同时，用 needed_observation 分别写明待查对象、原始记录或覆盖对照及预期结果。'
                      '预期相同则舍弃问题。',
        })
    if getattr(agent, 'stage', None) == 1 and (hypotheses := pending_hypotheses(agent)):
        items.append({
            'kind': 'hypotheses', 'hypothesis_ids': [node['id'] for node in hypotheses],
            'action': '按 hypothesis_ids 核对原陈述，回读或补查能直接证实或反驳它的原始观测。'
                      '在 hypotheses 中提交已有 id、evidence_ids 和 role=confirms 或 refutes。'
                      '证据不足时继续取证，追加依据可用 basis。',
        })
    return items


def pending_hypotheses(agent):
    if not getattr(agent, 'm3', False):
        return []
    return [node for node in agent._graph().hypothesis_memory.nodes.values()
            if node['status'] == 'pending']


def hypothesis_conflicts(agent):
    parked_layers = set(parked(agent.assessments, layers_for(agent)))
    conflicts = []
    for node in pending_hypotheses(agent):
        layers = {agent.registry.rules[rule]['layer'] if rule in agent.registry.rules
                  else rule.split(':', 1)[0] for rule in node['supports']}
        overlap = sorted(parked_layers & layers)
        if overlap:
            conflicts.append({'id': node['id'], 'layers': overlap, 'statement': node['statement']})
    return conflicts


def optional(assessments, layers=LAYERS):
    """Non-blocking strengthening: remaining R rules and C controls."""
    items = []
    for layer in layers:
        current = record(assessments, layer)
        state = current.get('state')
        cached = set(current.get('supported_rules', []))
        if state == 'candidate':
            rest = [rule for rule in predictions(layer) if rule not in cached]
            if rest:
                items.append({'layer': layer, 'kind': 'support_optional', 'rules': rest,
                              'status': 'candidate'})
            if controls(layer):
                items.append({'layer': layer, 'kind': 'control', 'rules': list(controls(layer)),
                              'status': 'candidate'})
        elif current.get('parked') and state not in ('excluded', 'skipped'):
            # An excluded layer is monotone: its rules were closed by the veto
            # and must not reappear as optional strengthening.
            rest = [rule for rule in predictions(layer) if rule not in cached]
            if rest:
                items.append({'layer': layer, 'kind': 'support_optional', 'rules': rest,
                              'status': 'parked'})
    return items


def ready(agent, complete=False):
    """Check the transition conditions for the active agent."""
    graph = getattr(agent, 'verify_candidate_worklist', False)
    layers = layers_for(agent)
    return ((graph or readers_done(agent))
            and bool(candidates(agent.assessments, layers))
            and not required_for(agent, complete)
            and not (graph and hypothesis_conflicts(agent)))


def early_exit(agent, complete=False):
    """True when ``complete`` closes the stage with layers left unsubmitted."""
    return bool(complete) and ready(agent, complete=True) and any(
        record(agent.assessments, layer).get('state') in (None, 'unsubmitted')
        for layer in layers_for(agent))


def skipped_record(layer):
    return {'layer': layer, 'state': 'skipped', 'support': [], 'contradictions': [],
            'controls': [], 'cf': [], 'cf_states': {}, 'veto_by': [],
            'support_state': 'unsubmitted', 'support_confirmed': False, 'parked': False,
            'supported_rules': [], 'cached_rules': [], 'optional_rules': [],
            'support_coverage_ids': [], 'cf_gaps': [], 'gaps': [],
            'explanation': '未在 Stage 1 内评估；由单候选早停跳过',
            'assessment_basis': 'engine_prune', 'validation': 'skipped'}


def freeze_skipped(agent):
    """Materialize unsubmitted layers as skipped so they never inflate candidates."""
    frozen = []
    for layer in layers_for(agent):
        current = agent.assessments.get(layer)
        if current is None or current.get('state') in (None, 'unsubmitted'):
            agent.assessments[layer] = skipped_record(layer)
            frozen.append(layer)
    return frozen


def effects(before, after, layers=LAYERS):
    """Pruning effects of one submission, for the compact feedback payload."""
    cached, pruned, closed, reasons = [], [], [], {}
    for layer in layers:
        old = before.get(layer) or {}
        new = after.get(layer) or {}
        state = new.get('state')
        confirmed_absent = state == 'unsupported' and not new.get('parked')
        if (state == 'excluded' or confirmed_absent) and old.get('state') != state:
            pruned.append(layer)
            reasons[layer] = 'CF veto' if state == 'excluded' else 'confirmed absent'
            closed.extend(predictions(layer) + counterfactuals(layer) + controls(layer))
        if new.get('state') == 'candidate' and old.get('state') != 'candidate':
            cached.extend(new.get('supported_rules', []))
        for rule in new.get('cf_states', {}):
            if rule not in old.get('cf_states', {}):
                closed.append(rule)
    return {'cached_rules': sorted(set(cached)), 'pruned_layers': pruned,
            'closed_rules': sorted(set(closed)), 'reasons': reasons}


def summary(agent):
    layers = layers_for(agent)
    graph = getattr(agent, 'verify_candidate_worklist', False)
    result = {'required': required_for(agent),
              'optional': [item for item in optional(agent.assessments, layers)
                           if not graph or item['status'] == 'parked'],
              'candidates': candidates(agent.assessments, layers),
              'parked': parked(agent.assessments, layers),
              'skipped': skipped(agent.assessments, layers),
              'readers_done': readers_done(agent)}
    if graph:
        result['hypothesis_conflicts'] = hypothesis_conflicts(agent)
    return result
