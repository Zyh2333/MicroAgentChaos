"""Batch front/back match MicroARCL; the middle is an LLM tool-calling loop."""
import argparse
import contextlib
import json
import random
import time
from pathlib import Path

from experiments.evidence_assoc.evolution import DEFAULT_COMBINATION_SIZE, DEFAULT_MAX_COMBINATIONS
import results_log
from agent_rca import _service_rank
from .agent import CounterfactualAgent
from .graph_agent import CounterfactualGraphAgent
from .evaluation import evaluate, evaluate_services, projection
from .io import ROOT, TOPOLOGY_MODES, FAULT_MODES, discover, load_sample, truth, write_json
from .reporting import summarize, write_sublogs
from .llm import ChatBackend, MAX_OUTPUT_TOKENS, REASONING_EFFORT, ReplayBackend
from .rules import LAYERS
from .service_io import SERVICE_DATASETS, SERVICE_TOPOLOGY_MODES, discover_services, load_service_sample
from .utils.conversation_log import ConversationLog, error_info
from .utils.graph_events import GraphEventLog
from .utils.sample_mapping import cases_from_mapping, sample_metadata, write_mapping
from .utils.injection_hits import select as select_hit_samples
from .utils import state_budget as graph_budget
from .utils import resume as resume_utils
from .utils.resume_batch import ResumeBatch


def best_rank(order, targets):
    ranks = [_service_rank(order, target) for target in targets]
    return min((r for r in ranks if r), default=0)


def run_batch(args, backend_factory=None, *, baseline_method=None):
    dataset = "MARBLEBench" if args.dataset == "MAR" else args.dataset
    application = SERVICE_DATASETS.get(dataset)
    service_level = application is not None
    fault_layer = getattr(args, "fault_layer", None)
    data_root = ROOT / "benchmark/data"
    if service_level:
        if fault_layer is not None:
            raise ValueError("--fault-layer 适用于 MDOC、MAR 和 MARBLEBench")
        if getattr(args, "topology_file", None):
            raise ValueError("服务级入口的拓扑来自标签命名空间内的 trace，请省略 --topology-file")
        root = Path(args.root) if args.root else data_root / "MicroCERCL/abnormal"
        if (root / application).is_dir():
            root /= application
        topology_modes = None if args.topology_modes == list(TOPOLOGY_MODES) else args.topology_modes
        fault_modes = None if args.fault_modes == list(FAULT_MODES) else args.fault_modes
        discovered = discover_services(root, application, topology_modes, fault_modes)
    else:
        root = Path(args.root) if args.root else data_root / dataset / "agent_faults/topology_runs"
        discovered = discover(root, args.topology_modes, args.fault_modes)
    if not discovered:
        raise ValueError("没有可用的带标签 sample；检查 --root 和样本筛选参数")
    other_layers = []
    if fault_layer is not None:
        matching = []
        for case in discovered:
            if fault_layer in truth(case.label)[0]:
                matching.append(case)
            else:
                other_layers.append(case)
        discovered = matching
        if not discovered and not getattr(args, "resume_from", None):
            raise ValueError(f"当前筛选条件下没有包含故障层级 {fault_layer} 的样本")
    skip_unhit = not service_level and getattr(args, 'skip_unhit_samples', True)
    cases, skipped = (discovered, []) if service_level else select_hit_samples(discovered, skip_unhit)
    output_dataset = "MAR" if dataset == "MARBLEBench" else dataset
    agent_name = getattr(args, "agent", "react")
    graph_agent = agent_name == "graph"
    m3 = getattr(args, "m3", False)
    resume_sources = getattr(args, 'resume_from', None)
    resumed_batch = ResumeBatch(resume_sources, output_dataset) if resume_sources else None
    prior_variant = (resume_utils.batch_variant(resumed_batch.mapping_path, resumed_batch.mapping)
                     if resumed_batch else None)
    graph_questions = getattr(args, "graph_questions", None)
    if graph_questions is None:
        graph_questions = bool((prior_variant or {}).get("graph_questions"))
    verify_graph = getattr(args, "verify_graph", None)
    if verify_graph is None:
        verify_graph = (bool((prior_variant or {}).get("verify_graph")) if resumed_batch else
                        False and graph_agent and m3 and args.backend == "llm" and baseline_method is None)
    dimensions = ("services",) if service_level else ("layers", "types")
    evaluate_rows = evaluate_services if service_level else evaluate
    if m3 and not graph_agent:
        raise ValueError("--m3 需要 --agent graph")
    if graph_questions and (not graph_agent or not m3 or baseline_method is not None):
        raise ValueError("--graph-questions 需要 --agent graph --m3")
    if verify_graph and (not graph_agent or baseline_method is not None):
        raise ValueError("--verify-graph 需要 --agent graph")
    variant = {"agent": agent_name}
    if graph_agent:
        variant = {"agent": "graph", "state_view": getattr(args, "state_view", "semantic"),
                   "workflow_version": CounterfactualGraphAgent.workflow_version,
                   "project_transcript": getattr(args, "project_transcript", False), "m3": m3,
                   "state_budget": getattr(args, "state_budget", 12000), "state_budget_policy": graph_budget.POLICY}
        if verify_graph:
            variant["verify_graph"] = True
        if graph_questions:
            variant.update(graph_questions=True, state_budget_policy=graph_budget.QUESTIONS_POLICY)
    if graph_agent and variant["state_budget"] < 2:
        raise ValueError("--state-budget 至少为 2 个字符")
    if service_level:
        variant["target"] = "services"
        variant["evidence_graph"] = graph_agent or getattr(args, "evidence_graph", False)
        if graph_agent and variant["state_view"] == "contribution":
            variant.update(m2_combination_size=args.m2_combination_size,
                           m2_max_combinations=args.m2_max_combinations)
    method = "MicroCEARCL" if baseline_method is None else baseline_method.name
    log_baseline_evaluation = getattr(baseline_method, "log_evaluation", None)
    if baseline_method is not None:
        variant = {"agent": method, "backend": args.backend, **baseline_method.variant(args)}
        if service_level:
            variant["target"] = "services"
    if args.backend == "llm":
        variant.update(reasoning_effort=REASONING_EFFORT, max_completion_tokens=args.max_tokens)
    sampling_count = getattr(args, "sampling_count", None)
    samples_from = getattr(args, "samples_from", None)
    if samples_from and resumed_batch:
        raise ValueError("原地续跑只需 --resume-from 指向要续跑的批次，请从命令中移除 --samples-from")
    if samples_from and sampling_count is not None:
        raise ValueError("--samples-from 不能与 --sampling-count 同用")
    sample_selection = saved_mapping = None
    if resumed_batch:
        sample_selection = resumed_batch.mapping.get("sample_selection")
        if sampling_count is not None and sampling_count != (sample_selection or {}).get("sampling_count"):
            raise ValueError("--sampling-count 与原批次记录不一致，请为新的抽样创建独立批次")
        if sample_selection is not None:
            saved_mapping = resumed_batch.mapping
    elif samples_from:
        path = Path(samples_from)
        if path.is_dir():
            path /= "mapping.json"
        saved_mapping = json.loads(path.read_text(encoding="utf-8"))
        sample_selection = saved_mapping.get("sample_selection", {"sampling_count": None})
    if saved_mapping is not None:
        # Resolve saved entries outside the requested layer without requiring injection hits for them.
        cases = cases_from_mapping(saved_mapping, cases + other_layers, dataset=output_dataset, data_root=root)
        if other_layers:
            excluded_paths = {case.path for case in other_layers}
            selected = [case for case in cases if case.path not in excluded_paths]
            if samples_from and len(selected) != len(cases):
                if not selected:
                    raise ValueError(f"--samples-from 名单中没有包含故障层级 {fault_layer} 的样本")
                sample_selection = {**sample_selection, "sampling_count": None}
            cases = selected
    elif not resumed_batch and sampling_count is not None:
        if not 0 < sampling_count <= len(cases):
            raise ValueError(f"--sampling-count 必须大于零且不超过符合筛选条件的样本数（{len(cases)}）")
        cases = random.sample(cases, sampling_count)
        sample_selection = {"sampling_count": sampling_count}
    planned_cases = cases if sample_selection is not None else None

    print("config:" + "\n" + str(variant))
    resume_info, resume_skipped = None, []
    if getattr(args, 'resume', False) or getattr(args, 'resume_from', None):
        resume_root = results_log.out_root(output_dataset, method)
        index = resume_utils.load_index(
            output_dataset,
            output_root=resume_root if getattr(args, 'resume', False) else None,
            sources=getattr(args, 'resume_from', None),
            only_success=getattr(args, 'resume_retry_failed', False), variant=variant,
            target_mapping=resumed_batch.mapping_path if resumed_batch else None)
        cases, resume_skipped = resume_utils.filter_cases(cases, root, output_dataset, index)
        resume_info = resume_utils.summary(index)
        print(f"Resume: {resume_info['executed_samples']} executed sample keys from "
              f"{len(resume_info['mappings'])} mapping(s); skipped {len(resume_skipped)}.",
              flush=True)
    if args.limit is not None:
        cases = cases[:args.limit]
    if not cases:
        print("No samples remain after selection/resume; refreshing the batch record.",
              flush=True)
    def factory():
        if backend_factory:
            return backend_factory()
        return ReplayBackend(args.replay) if args.backend == "replay" else ChatBackend(
            args.model, args.base_url, args.timeout, args.max_tokens)
    # Fail fast on missing credentials before creating success-looking result logs.
    # One backend (and HTTP connection pool) serves the whole batch: a fresh client
    # per sample leaked sockets and memory across long runs.
    backend = factory() if cases and args.backend != "offline" else None
    rows = resumed_batch.rows if resumed_batch else []
    tag = args.tag or (f"microcearcl_{args.backend}_{args.evidence_mode}_{output_dataset}"
                       + ("_graph" if graph_agent else ""))
    if baseline_method is not None and not args.tag:
        tag = f"{method.lower()}_{args.backend}_{args.evidence_mode}_{output_dataset}"
    if not args.tag and graph_agent:
        tag += f"_{variant['state_view']}" + ("_zip" if variant["project_transcript"] else "") + ("_m3" if m3 else "")
        if verify_graph:
            tag += "_verify"
        if graph_questions:
            tag += "_questions"
    if resumed_batch:
        tag = resumed_batch.tag
    targets = "service" if service_level else "layer,fault_type"
    headers = [f"{'MicroCloudEdgeAgentRootCauseLocalization' if baseline_method is None else method} root={root}",
               f"backend={args.backend}; mode={args.evidence_mode}; "
               f"agent={variant['agent']}; targets={targets}",
               f"evidence_graph={getattr(args, 'evidence_graph', False) or graph_agent}",
               "Ranking labels are used only for evaluation."]
    if graph_agent:
        headers.append(f'graph_variant={variant}')
    if planned_cases is not None:
        headers.append(f"planned_samples={len(planned_cases)}; sampling_count={sample_selection['sampling_count']}")
    if resume_info is not None:
        headers.append(f"resume={len(resume_info['mappings'])} mapping(s); "
                       f"skipped_executed={len(resume_skipped)}")
    output_context = (resumed_batch.open(headers) if resumed_batch else
                      results_log.open_batch(output_dataset, method, tag, headers, reserve_sample_dir=True))
    with contextlib.ExitStack() as cleanup, output_context as (out_root, ts):
        if backend is not None and hasattr(backend, "close"):
            cleanup.callback(backend.close)
        out = Path(out_root)
        identities = ([resumed_batch.identity(case, root, output_dataset) for case in cases]
                      if resumed_batch else [sample_metadata(case) for case in cases])
        mapping_cases = planned_cases if planned_cases is not None and not resumed_batch else cases
        mapping_path = write_mapping(out / "samples" / ts, mapping_cases, dataset=output_dataset,
                                     tag=tag, data_root=root, identities=identities if resumed_batch else None,
                                     variant=variant, sample_selection=sample_selection)
        mapping_relative = str(mapping_path.relative_to(out))
        mapped_samples = json.loads(mapping_path.read_text(encoding="utf-8"))["samples"]
        row_order = {sid: i for i, sid in enumerate(mapped_samples)}
        report_groups = {key for entry in mapped_samples.values()
                         for key in ((entry["topology_mode"],),
                                     (entry["topology_mode"], entry["fault_mode"]))}
        print(f"Sample mapping: {mapping_path}")
        selection = {'discovered': len(discovered), 'selected': len(cases), 'skipped': len(skipped),
                     'limit': args.limit, 'fault_layer': fault_layer, 'skip_unhit_samples': skip_unhit,
                     'sampling_count': sample_selection['sampling_count'] if sample_selection else None,
                     'resume': resume_info, 'resume_skipped': len(resume_skipped)}
        if planned_cases is not None:
            selection['planned'] = len(planned_cases)
        if resumed_batch:
            selection, skipped = resumed_batch.selection(selection, skipped)
        write_json(out / f'selection-{tag}_{ts}.json',
                   {'selection': selection, 'skipped_samples': skipped,
                    'resume_skipped': resume_skipped})
        def save_results():
            rows.sort(key=lambda row: row_order.get(row.get("sample_id"), len(row_order)))
            metrics = evaluate_rows(rows)
            write_json(out / f"results-{tag}_{ts}.json", {
                **(resumed_batch.payload if resumed_batch else {}), 'sample_mapping': mapping_relative,
                'selection': selection, 'skipped_samples': skipped, 'resume_skipped': resume_skipped,
                'rows': rows, 'metrics': metrics})
            write_json(out / f"metrics-{tag}_{ts}.json", metrics)
            if resumed_batch:
                categories = sorted({r["category"] for r in rows})
                for dimension in dimensions:
                    write_sublogs(out, ts, tag + "_" + dimension,
                                  projection(rows, dimension), categories=categories,
                                  groups=report_groups)
        save_results()
        print(f"Found {len(discovered)} labeled samples; selected={len(cases)}, "
              f"skipped={len(skipped)}, resume_skipped={len(resume_skipped)}.")
        for item in skipped:
            print(f"[skip] {item['case']}: {item['reason']}")
        for item in resume_skipped:
            print(f"[resume-skip] {item['case']}: {item['reason']}")
        for case, identity in zip(cases, identities):
            gt_layers, gt_types = ([], []) if service_level else truth(case.label)
            gt = case.label["service"] if service_level else ",".join(gt_layers)
            results_log.sample_banner(f"{case.topology_mode}/{case.fault_mode}", case.name,
                                      gt, case.label.get("fault_type", ""))
            started = time.perf_counter()
            artifact = mapping_path.parent / identity["artifact"]
            if resumed_batch:
                resumed_batch.reset_sample(identity)
                rows[:] = [row for row in rows if row.get("sample_id") != identity["sample_id"]]
                save_results()
            conversation = ConversationLog(artifact)
            graph_events = GraphEventLog(artifact)
            propositions_path = artifact.with_suffix(".propositions.json")
            agent = None
            result, error = {}, None
            read_seconds = None
            try:
                sample = (load_service_sample(case.path, case.namespace, args.baseline) if service_level else
                          load_sample(case.path, args.baseline, args.evidence_mode,
                                      topology_file=getattr(args, 'topology_file', None)))
                read_seconds = time.perf_counter() - started
                if baseline_method is not None:
                    agent = baseline_method.agent(backend, args, service_level)
                elif graph_agent:
                    agent = CounterfactualGraphAgent(
                        backend, args.max_rounds, args.max_tool_calls,
                        degree_budget=getattr(args, "evidence_degree_budget", 6),
                        commit_every=args.commit_every,
                        graph_event_sink=graph_events.write,
                        state_view=getattr(args, "state_view", "semantic"), m3=m3,
                        verify_graph=verify_graph, graph_questions=graph_questions,
                        state_budget=getattr(args, "state_budget", 12000),
                        project_transcript=getattr(args, "project_transcript", False),
                        context_budget=getattr(args, "context_budget", 24000),
                        m2_combination_size=getattr(args, "m2_combination_size",
                                                    DEFAULT_COMBINATION_SIZE),
                        m2_max_combinations=getattr(args, "m2_max_combinations",
                                                     DEFAULT_MAX_COMBINATIONS))
                else:
                    agent = CounterfactualAgent(
                        backend, args.max_rounds, args.max_tool_calls,
                        commit_every=args.commit_every,
                        evidence_graph=getattr(args, "evidence_graph", False),
                        evidence_degree_budget=getattr(args, "evidence_degree_budget", 6),
                        graph_event_sink=graph_events.write)
                def checkpoint(value):
                    write_json(artifact, {**value, "sample_metadata": identity, "sample_mapping": mapping_relative})
                    trace = getattr(agent, "proposition_trace", None)
                    if (trace is not None and value["termination"] == "running"
                            and trace.sequence != getattr(checkpoint, "proposition_sequence", -1)):
                        write_json(propositions_path, trace.document(value["termination"]))
                        checkpoint.proposition_sequence = trace.sequence
                    last = next(iter(value.get("trajectory", [])[-1:]), {})
                    progress = (last.get('round', 0), value['stage'], value['termination'])
                    if progress != getattr(checkpoint, "last_progress", None):
                        memory = value.get("timing") or {}
                        print(f"[agent] round={progress[0]} stage={value['stage']} "
                              f"candidates={value['candidate_layers']} state={value['termination']} "
                              f"rss={memory.get('rss_mb')}MB peak={memory.get('peak_rss_mb')}MB", flush=True)
                        checkpoint.last_progress = progress
                result = agent.diagnose(sample, checkpoint=checkpoint, event_sink=conversation.emit)
            except Exception as exc:
                error = type(exc).__name__
                details = error_info(exc, include_traceback=True)
                conversation.emit("execution_error", {"error": details})
                if artifact.is_file():
                    result = json.loads(artifact.read_text(encoding="utf-8"))
                result["termination"] = "execution_error"
                result["execution_error"] = details
                location = details["traceback"][-1]
                print(f"[error] {error} at {location['file']}:{location['line']} "
                      f"in {location['function']} (see conversation log)", flush=True)
                if read_seconds is None:
                    read_seconds = time.perf_counter() - started
            trace = getattr(agent, "proposition_trace", None)
            if trace is not None:
                write_json(propositions_path, trace.document(result["termination"]))
            # Evaluation metadata is attached only after the agent returns.
            # A budget-exhausted run may still carry a salvaged last ordering.
            diagnosis = result.get("diagnosis") or {}
            completed = result.get("termination") == "completed"
            row = {"case": case.name, "load": case.load,
                   "sample_id": identity["sample_id"], "sample_path": identity["sample_path"],
                   "sample_path_absolute": identity["sample_path_absolute"], "sample_mapping": mapping_relative,
                   "fault": case.label.get("fault_type", ""),
                   "category": case.application if service_level else "+".join(gt_layers) or "unlabeled",
                   "status": "success" if completed else "failed", "error": error,
                   "termination": result.get("termination", "input_error"),
                   "backend": args.backend, "evidence_mode": args.evidence_mode, **variant,
                   "topology_mode": case.topology_mode, "fault_mode": case.fault_mode,
                   "persistence": case.fault_mode,
                   "token_usage": result.get("token_usage") or {},
                   "diagnostic_status": diagnosis.get("diagnostic_status"),
                   "rounds_to_stage2": (result.get("context") or {}).get("stage_two_round"),
                   "commit_every": args.commit_every,
                   "submit_checkpoints": (result.get("context") or {}).get("submit_checkpoints", 0),
                   "context_max_prompt_tokens": (result.get("context") or {}).get("max_prompt_tokens"),
                   "truncations": (result.get("context") or {}).get("truncations", 0),
                   "unexplained_reason": diagnosis.get("unexplained_reason"),
                   "salvaged": bool(diagnosis.get("salvaged")),
                   **({"fallback_candidates": diagnosis["fallback_candidates"]}
                      if "fallback_candidates" in diagnosis else {}),
                   "timing": {"read": read_seconds, **result.get("timing", {}), "total": time.perf_counter() - started},
                   "artifact": str(artifact.relative_to(out)),
                   "conversation_jsonl": str(conversation.jsonl_path.relative_to(out)),
                   "conversation_log": str(conversation.text_path.relative_to(out)),
                   **({"proposition_trace": str(propositions_path.relative_to(out))} if trace is not None else {}),
                   "verify_jsonl": (str(conversation.verify_jsonl_path.relative_to(out))
                                    if conversation.verify_jsonl_path.is_file() else None),
                   "graph_events_log": (str(graph_events.path.relative_to(out))
                                        if graph_events.path.is_file() else None)}
            if service_level:
                order = diagnosis.get("service_order", [])
                rank = order.index(gt) + 1 if gt in order else 0
                row.update(namespace=case.namespace, application=case.application, true_services=[gt],
                           service_order=order, service_rank=rank, gt=gt, rank=rank,
                           candidate_services=result.get("candidate_layers", []),
                           excluded_services=result.get("excluded_layers", []),
                           top1=next(iter(order), None), root_cause=case.label.get("root_cause", ""))
                if log_baseline_evaluation:
                    log_baseline_evaluation(row, conversation.emit)
            else:
                layer_order = diagnosis.get("layer_order", [])
                fault_order = diagnosis.get("fault_order", [])
                row.update({
                    "true_layers": gt_layers, "true_types": gt_types,
                    "candidate_layers": result.get("candidate_layers", []),
                    "excluded_layers": result.get("excluded_layers", []),
                    "unsupported_layers": result.get("unsupported_layers", []),
                    "supported_layers": [k for k, v in result.get("layers", {}).items()
                                        if v.get("support_state") == "present"],
                    "vetoed_supported_layers": [k for k, v in result.get("layers", {}).items()
                                               if v.get("state") == "excluded"
                                               and v.get("support_state") == "present"],
                    "parked_layers": result.get("parked_layers", []),
                    "skipped_layers": result.get("skipped_layers", []),
                    "rules_cached": sum(len(v.get("supported_rules", []))
                                       for v in result.get("layers", {}).values()),
                    "rules_pruned": sum(len(entry.get("closed_rules", []))
                                       for entry in result.get("pruning_log", [])),
                    "layer_order": layer_order, "fault_order": fault_order,
                    "layer_rank": best_rank(layer_order, gt_layers), "fault_rank": best_rank(fault_order, gt_types),
                })
                if method in ("GALA", "RCLAgent-V2", "OpenRCA"):
                    raw_layers = diagnosis.get("raw_layer_order", [])
                    raw_types = diagnosis.get("raw_fault_order", [])
                    row.update(raw_layer_order=raw_layers, raw_fault_order=raw_types,
                               raw_layer_rank=best_rank(raw_layers, gt_layers),
                               raw_fault_rank=best_rank(raw_types, gt_types))
            write_json(artifact, {**result, "sample_metadata": identity, "sample_mapping": mapping_relative, "evaluation": row})
            rows.append(row)
            save_results()
            tokens = (row.get("token_usage") or {}).get("total_tokens")
            if service_level:
                print(f"[eval] service rank={row['service_rank']} top1={row['top1']} "
                      f"tokens={tokens} termination={row['termination']}")
            else:
                print(f"[eval] layer rank={row['layer_rank']} fault-type rank={row['fault_rank']} "
                      f"retained={row['candidate_layers']} tokens={tokens} "
                      f"termination={row['termination']}")
                if "raw_layer_rank" in row:
                    print(f"[eval] pre-filter layer rank={row['raw_layer_rank']} fault-type rank={row['raw_fault_rank']} "
                          f"layer_order={row['raw_layer_order']} fault_order={row['raw_fault_order']}")
        categories = sorted({r["category"] for r in rows})
        for dimension in dimensions:
            summarize(tag + "_" + dimension, projection(rows, dimension), categories=categories)
        print("\nService-level metrics:" if service_level else "\nTwo-dimensional metrics:")
        print(json.dumps(evaluate_rows(rows, False), ensure_ascii=False, indent=2))
    for dimension in dimensions:
        write_sublogs(out_root, ts, tag + "_" + dimension, projection(rows, dimension), categories=categories)
    write_json(Path(out_root) / f"metrics-{tag}_{ts}.json", evaluate_rows(rows))
    return rows


def parser(*, service_only=False, description=None, comparison=False, offline=False):
    ap = argparse.ArgumentParser(description=description or
                                 ("MicroCEARCL 云边微服务故障定位" if service_only else __doc__))
    datasets = tuple(SERVICE_DATASETS) if service_only else ("MDOC", "MAR", "MARBLEBench", *SERVICE_DATASETS)
    dataset_aliases = {"sockshop": "sock_shop", "sock-shop": "sock_shop"} if offline and service_only else {}
    ap.add_argument("--dataset", type=lambda value: dataset_aliases.get(value, value), choices=datasets,
                    required=service_only, default=None if service_only else "MDOC")
    ap.add_argument("--root", help="服务数据默认使用 benchmark/data/MicroCERCL/abnormal 下对应的应用目录"
                    if service_only else "覆盖 benchmark/data 下所选数据集的默认目录")
    ap.add_argument("--limit", type=int,
                    help="在跳过已执行样本之后，本次最多执行的新样本数")
    ap.add_argument("--sampling-count", type=int, default=None,
                    help="从符合筛选条件的样本中随机不放回抽取 N 个，默认全量")
    ap.add_argument("--samples-from",
                    help="读取 mapping.json 或批次目录中的样本名单，用同一批样本创建对照批次")
    ap.add_argument("--resume", action="store_true",
                    help="扫描当前 dataset 的历史 mapping.json，跳过已有终态结果的 sample")
    ap.add_argument("--resume-from", nargs="+",
                    help="原地更新第一个指定批次的样本、日志和完整汇总；额外来源用于跳过已执行样本")
    ap.add_argument("--resume-retry-failed", action="store_true",
                    help="resume 时只跳过成功样本，重跑失败/预算耗尽样本")
    if offline:
        ap.set_defaults(backend="offline", baseline=None)
    else:
        ap.add_argument("--backend", choices=("llm", "replay"), default="llm")
        ap.add_argument("--replay", help="离线回放 JSON；仅验证管线，不报告为真实 LLM 结果")
        ap.add_argument("--model")
        ap.add_argument("--base-url")
        ap.add_argument("--timeout", type=float, default=300)
        ap.add_argument("--max-tokens", type=int, default=MAX_OUTPUT_TOKENS,
                        help="单次模型请求的输出 token 上限，含推理和正文（默认及最高 %(default)s）")
        ap.add_argument("--max-rounds", type=int, default=32)
        ap.add_argument("--max-tool-calls", type=int, default=100)
    ap.add_argument("--tag")
    topology_choices = SERVICE_TOPOLOGY_MODES if service_only else (*TOPOLOGY_MODES, *SERVICE_TOPOLOGY_MODES)
    ap.add_argument("--topology-modes", nargs="+", choices=topology_choices,
                    default=None if service_only else list(TOPOLOGY_MODES),
                    help="协同模式或服务故障所在的云边位置")
    ap.add_argument("--fault-modes", nargs="+", choices=(*FAULT_MODES, "unrecorded"),
                    default=None if service_only else list(FAULT_MODES),
                    help="故障持续模式；传统样本未记录时使用 unrecorded")
    if not service_only:
        ap.add_argument("--fault-layer", type=str.upper, choices=LAYERS,
                        help="MDOC/MAR 仅选择标签包含指定故障层级的样本")
    if not offline:
        ap.add_argument("--baseline", help="可选，同条件正常 sample，用于请求处理延迟对照")
        ap.add_argument('--topology-file', help='MDOC/MAR 可选的节点区域/CIDR 元数据 JSON；服务级拓扑由 trace 提供')
        ap.add_argument('--skip-unhit-samples', action=argparse.BooleanOptionalAction, default=True,
                        help='MDOC/MAR 默认跳过注入命中为 0 或缺少命中计数的 sample；单独记录且不计入准确率')
        ap.add_argument("--context-budget", type=int, default=24000,
                        help="模型输入中的观测文本预算（字符）" if comparison else "transcript 投影后的字符预算")
    ap.add_argument("--evidence-mode", choices=("runtime",), default="runtime")
    if comparison or offline:
        ap.set_defaults(agent=None, commit_every=None, m2_combination_size=DEFAULT_COMBINATION_SIZE,
                        m2_max_combinations=DEFAULT_MAX_COMBINATIONS, m3=False)
        return ap
    ap.add_argument("--agent", choices=("react", "graph"), default="react",
                    help="react=ReAct 基线（默认）；graph=证据图引导的主循环")
    ap.add_argument("--commit-every", type=int, default=5,
                    help="连续 N 轮无 Stage-1 提交时强制一次 submit 检查点；0 关闭周期检查点")
    ap.add_argument("--evidence-graph", action=argparse.BooleanOptionalAction, default=False,
                    help="只读证据图：额外暴露 read_evidence_graph 工具与对应提示词；不改变诊断协议")
    ap.add_argument("--evidence-degree-budget", type=int, default=6,
                    help="证据图中每个观测允许的最大 DEPENDENT 度数；超出降级为 UNKNOWN")
    ap.add_argument("--state-view", choices=("semantic", "contribution"), default="semantic",
                    help="graph agent 的证据状态：semantic=固定上限语义视图；"
                         "contribution=按边际贡献字典序填充")
    ap.add_argument("--state-budget", type=int, default=12000,
                    help="每轮 graph 对象序列化后的总字符预算（证据、命题、活动状态、M3 假设共用）")
    ap.add_argument("--m2-combination-size", type=int, default=DEFAULT_COMBINATION_SIZE,
                    help="contribution 模式下每次反事实删除的证据数（默认 %(default)s）")
    ap.add_argument("--m2-max-combinations", type=int, default=DEFAULT_MAX_COMBINATIONS,
                    help="contribution 模式下每轮最多检验的组合数（默认 %(default)s）")
    ap.add_argument("--project-transcript", action=argparse.BooleanOptionalAction, default=False,
                    help="实验选项，默认关闭；将历史工具结果折叠为证据引用")
    ap.add_argument("--m3", action=argparse.BooleanOptionalAction, default=False,
                    help="graph agent 保存跨轮假设，并按含命题的子图重叠率引导取证")
    ap.add_argument("--graph-questions", action=argparse.BooleanOptionalAction, default=None,
                    help="展示证据图增量并用有出处的预期生成 M3 假设")
    ap.add_argument("--verify-graph", action=argparse.BooleanOptionalAction, default=None,
                    help="从第二次提交起复核图中的证据边，LLM 的 graph + M3 配置默认开启")
    return ap


def validate_args(ap, args):
    if args.backend == "replay" and not args.replay:
        ap.error("--backend replay 需要 --replay")
    if args.backend != "offline" and min(args.max_rounds, args.max_tool_calls, args.timeout, args.max_tokens) <= 0:
        ap.error("预算和 timeout 必须大于零")
    if args.backend == "llm" and args.max_tokens > MAX_OUTPUT_TOKENS:
        ap.error(f"--max-tokens 不能超过 {MAX_OUTPUT_TOKENS}")
    if args.m3 and args.agent != "graph":
        ap.error("--m3 需要 --agent graph")
    if getattr(args, "graph_questions", False) and (args.agent != "graph" or not args.m3):
        ap.error("--graph-questions 需要 --agent graph --m3")
    if getattr(args, "verify_graph", False) and args.agent != "graph":
        ap.error("--verify-graph 需要 --agent graph")
    if args.commit_every is not None and args.commit_every < 0:
        ap.error("--commit-every 不能为负数（0 表示关闭周期检查点）")
    if args.m2_combination_size < 1 or args.m2_max_combinations < 1:
        ap.error("--m2-combination-size 和 --m2-max-combinations 必须为正整数")
    if args.limit is not None and args.limit <= 0:
        ap.error("--limit 必须大于零")
    if args.tag and (Path(args.tag).name != args.tag or args.tag in (".", "..")):
        ap.error("--tag 必须为单个文件名")


def main(argv=None, *, service_only=False):
    ap = parser(service_only=service_only)
    args = ap.parse_args(argv)
    validate_args(ap, args)
    return run_batch(args)


if __name__ == "__main__":
    main()
