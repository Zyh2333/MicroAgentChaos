"""Internal workflow utility: finish_layer_stage.

Stage 1 closes when every blocking work item is decided and a supported
candidate remains.
"""
import json

from ..rules import TYPES
from . import worklist

NAME = "finish_layer_stage"


def run(agent, args):
    graph = getattr(agent, 'verify_candidate_worklist', False)
    complete = bool(args.get("complete")) and not graph
    if not graph and not worklist.readers_done(agent):
        raise ValueError("Agent 必须先调用观测工具：" + "、".join(worklist.readers_for(agent)))
    layers = worklist.layers_for(agent)
    remaining = worklist.required_for(agent, complete)
    if remaining:
        raise ValueError("仍有必需项未完成。请按清单中的规则和 action 继续核查。\n"
                         + json.dumps(remaining, ensure_ascii=False))
    candidates = worklist.candidates(agent.assessments, layers)
    if not candidates:
        raise ValueError("进入 Stage 2 前至少需要一个有证据支持的候选")
    if graph:
        conflicts = worklist.hypothesis_conflicts(agent)
        if conflicts:
            raise ValueError("仍有假设涉及暂挂层：" + json.dumps(conflicts, ensure_ascii=False))
        agent.stage_one_candidates = tuple(candidates)
    early_exit = worklist.early_exit(agent, complete)
    skipped = worklist.freeze_skipped(agent) if complete else []
    agent.stage = 2
    types = getattr(agent.registry, "types", TYPES)
    support = {layer: [{'rule_id': row['rule_id'], 'evidence_id': row['evidence_id']}
                       for row in agent.assessments[layer].get('support', [])][:6]
               for layer in candidates}
    if getattr(agent.registry, "service_level", False):
        next_step = ("证据齐备时一次提交全部候选服务的 service_order。" if graph
                     else "只在 strict_candidates 内排序服务，提交 service_order。")
    elif graph:
        next_step = "继续区分候选类型；证据齐备后一次提交所有候选层和类型，可引用任一阶段的图中原始记录。"
    else:
        next_step = "只在 candidate_layers 内排序和细分类；支持证据仅用于排序，细分类必须引用第二阶段新读的记录"
    return {"stage": 2, "candidates": candidates, "strict_candidates": candidates,
            "fault_types": {k: types[k] for k in candidates if k in types},
            "controls": {k: agent.assessments[k].get('controls', []) for k in candidates},
            "cf_states": {k: agent.assessments[k].get('cf_states', {}) for k in candidates},
            "support_evidence": support,
            "optional_work": worklist.summary(agent)["optional"],
            "excluded_layers": [k for k, v in agent.assessments.items()
                                if v.get("state") == "excluded"],
            "unsupported_layers": [k for k, v in agent.assessments.items()
                                   if v.get("state") == "unsupported"],
            "parked_layers": worklist.parked(agent.assessments, layers),
            "skipped_layers": skipped,
            "early_exit": early_exit, "next": next_step}
