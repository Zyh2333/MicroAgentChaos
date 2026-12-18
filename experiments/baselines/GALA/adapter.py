"""GALA+ orchestration and its two benchmark diagnosis targets."""
from functools import partial

from experiments.baselines.microcearcl_adapter import BaselineAgent, ordered_strings, raw_fault_rankings
from experiments.baselines.microcearcl_data import execution_traces, mesh_traces
from experiments.baselines.microcearcl_fault_domains import layer_assessments, type_diagnoses
from experiments.microcearcl.rules import BOUNDARY_TYPES, LAYERS, TYPES, contract, counterfactuals, predictions, type_contract
from experiments.microcearcl.service_io import SERVICE_DATASETS

from .context import DiagnosticBundles, fit_context, pod_metric_frame
from .investigation import investigate, progress, progress_stage
from .ranking import consolidate, incident_onset, metric_ranking, strix

name = "GALA"


def variant(args):
    domain = args.dataset not in SERVICE_DATASETS
    return {"implementation": "GALA+ paper reimplementation, §3 / Algorithm 1",
            "gala_branches": args.gala_branches, "gala_neighbor_batch": args.gala_neighbor_batch,
            "gala_confidence": args.gala_confidence,
            **({"target": "layers_and_types", "fault_domain_diagnosis": "gala_investigation_synthesis"}
               if domain else {})}


def agent(backend, args, service_level):
    method = diagnose_services if service_level else diagnose_failure_layers_types
    return BaselineAgent(backend, args, service_level, partial(method, args=args), direct_domains=not service_level)


def dependency_traces(telemetry):
    mesh = list(mesh_traces(telemetry.sample, span_references=True))
    if any(trace.spans[a].service != trace.spans[b].service for trace in mesh for a, b in trace.edges):
        return mesh
    execution = list(execution_traces(telemetry.sample, set(telemetry.services), span_instances=True))
    return execution or mesh


def discover_hypotheses(telemetry, session, args, *, domain_rules=""):
    # One round each for consolidation, investigation and final synthesis.
    if session.max_rounds - session.rounds < 3:
        progress(f"Phase I skipped reason=round_budget_exhausted "
                 f"available={session.max_rounds - session.rounds} required=3")
        return {"reason": "fusion, investigation and synthesis require three rounds"}, "round_budget_exhausted"
    with progress_stage("Phase I coarse_ranking"):
        traces = dependency_traces(telemetry)
        pods = pod_metric_frame(telemetry)
        onset, onset_source = incident_onset(telemetry, traces)
        metrics = metric_ranking(telemetry, onset, pods)
        graph, trace_ranks = strix(traces)
        trace_source = traces[0].source if traces else None
        progress(f"Phase I inputs onset={onset} onset_source={onset_source} trace_source={trace_source} "
                 f"traces={len(traces)} nodes={graph.number_of_nodes()} edges={graph.number_of_edges()} "
                 f"metric_candidates={len(metrics)} trace_candidates={len(trace_ranks)}")
    native = {"metric_ranking": metrics, "trace_ranking": trace_ranks, "incident_onset": onset,
              "incident_onset_source": onset_source, "trace_source": trace_source}
    if not metrics and not trace_ranks:
        progress("Phase I hypothesis_fusion skipped reason=no_usable_metric_or_trace_candidates")
        return {**native, "reason": "no usable metric changes or trace observations"}, "input_error"

    # With the normal budget, reserve both Evidence Synthesis and Remediation.
    # A three-round run can still return a ranking with one investigation.
    report_rounds = int(session.max_rounds - session.rounds >= 4)
    reserve = 1 + report_rounds
    with progress_stage("Phase I hypothesis_fusion"):
        priors, fusion = consolidate(session, telemetry, metrics, trace_ranks, reserve=reserve + 1)
    native.update(hypothesis_fusion=fusion, fused_ranking=priors)
    if not priors:
        progress("Phase I hypothesis_fusion stopped reason=no_valid_fused_candidates")
        return native, "invalid_diagnosis"
    progress(f"Phase I fused_ranking candidates={len(priors)} top_service={priors[0]['service']!r}")
    target = "layers_and_types" if domain_rules else "service"
    with progress_stage("Phase II context_preparation", f"target={target}"):
        bundles = DiagnosticBundles(telemetry, graph, traces, pods, onset, domains=bool(domain_rules))
        observed_pods = set(pods.columns.get_level_values(0))
        observed_pods.update(row["pod"] for errors, normal in bundles.log_rows.values()
                             for row in [*errors, *normal] if row.get("pod"))
        progress(f"Phase II context observed_pods={len(observed_pods)} "
                 f"metric_series={len(bundles.metrics.columns)} pod_metric_series={len(bundles.pod_metrics.columns)} "
                 f"log_services={len(bundles.log_rows)} event_services={len(bundles.events)}")
    with progress_stage("Phase III graph_investigation"):
        memory, branches = investigate(session, bundles, graph, priors, args, domain_rules, reserve=reserve)
        progress(f"Phase III memory assessments={len(memory)} branches={len(branches)} "
                 f"rounds={session.rounds}/{session.max_rounds}")
    native.update(investigation=memory, branches=branches, remediation_reserved=bool(report_rounds),
                  observed_pods=sorted(observed_pods))
    return native, "completed"


def synthesis_context(native):
    seed_order = {row["service"]: index for index, row in enumerate(native["fused_ranking"])}
    memory = sorted(native["investigation"], key=lambda item: seed_order[item["seed"]])
    observations = {row["id"]: row for item in memory for row in item["observations"]}
    # Keep the observation rows behind citations in every branch's assessment.
    assessments = [{key: item[key] for key in (
        "service", "seed", "confidence", "evidence_summary", "causal_reasoning", "supporting_factors",
        "contradicting_factors", "layer_hypotheses", "evidence_ids") if key in item} for item in memory]
    progress(f"Phase IV evidence_context assessments={len(assessments)} observations={len(observations)}")
    return {"fused_ranking": native["fused_ranking"], "investigation": assessments,
            "observations": list(observations.values())}


ARBITRATION = (
    "You are the Evidence Synthesis Agent. Use the confidence and provenance in the consolidated "
    "ranking as grounded priors. Justify a departure using the investigation memory. Promote a "
    "candidate when its causal chain explains the symptoms and counterevidence across the explored "
    "branches. Separate originating failures from propagated symptoms. Include causal_chain and "
    "ranking_rationale in the JSON response. ")


def remediation_agent(session, diagnosis, native):
    """Phase IV — generate an incident narrative and three remediation horizons."""
    if not native["remediation_reserved"]:
        progress("Phase IV remediation skipped reason=round_budget")
        return {}
    with progress_stage("Phase IV remediation"):
        context = fit_context({"diagnosis": diagnosis}, {
            "investigation": [{k: row[k] for k in ("service", "causal_reasoning", "evidence_summary") if k in row}
                              for row in native["investigation"]]}, session.context_budget)
        response = session.ask(
            "remediation",
            'Summarize the diagnosed failure mechanism and its observed propagation. Provide one specific action '
            'for immediate mitigation, one for permanent fix, and one for prevention, in that order. '
            'Tie each action to the diagnosis or an observation. Include any supporting detail in the same string.\n'
            'Return one JSON object with the exact fields and value types shown below.\n'
            '{"incident_summary":"<grounded incident summary>","action_recommendation":'
            '["<immediate mitigation>","<permanent fix>","<prevention>"]}\n'
            'Replace the placeholders with nonempty text. action_recommendation must be an array of exactly '
            'three strings. Do not wrap items in objects or add fields, Markdown fences, or surrounding prose.',
            context, enforce_round_budget=True)
    actions = response.get("action_recommendation")
    summary = response.get("incident_summary")
    if isinstance(actions, list):
        actions = [action.get("action") if isinstance(action, dict) else action for action in actions]
    if (isinstance(summary, str) and summary.strip() and isinstance(actions, list)
            and len(actions) == 3 and all(isinstance(action, str) and action.strip() for action in actions)):
        return {"incident_summary": summary, "action_recommendation": actions}
    progress("Phase IV remediation result status=invalid_response")
    return {"status": "invalid_response"}


def diagnose_services(telemetry, session, _reserve, *, args):
    native, status = discover_hypotheses(telemetry, session, args)
    if status != "completed":
        return [], native, status
    with progress_stage("Phase IV evidence_synthesis", "target=service"):
        synthesis = session.ask(
            "synthesis", ARBITRATION +
            'Rank candidate services from most to least likely using their exact names from fused_ranking '
            'or investigation. Preserve version and edge suffixes. Include ranked services in service_order '
            'even when there is no corresponding pod in pod_order. Rank observed pods by exact name only '
            'when the evidence attributes a mechanism to a pod.\n'
            'Return one JSON object using the structure shown below.\n'
            '{"pod_order":["<observed pod name>"],"service_order":["<candidate service name>"],'
            '"fault_hypotheses":[{"service":"<candidate service name>","fault":"<mechanism>",'
            '"confidence":0.0,"evidence_ids":[]}],"causal_chain":"<causal chain>",'
            '"ranking_rationale":"<ranking rationale>"}\n'
            'Both pod_order and service_order must be arrays of plain strings. Put only one exact name in '
            'each ranking entry. Never put objects, scores, or explanations in either ranking array. '
            'Put per-candidate metadata in fault_hypotheses. Use [] for an empty ranking. Before returning, '
            'check that every entry in both ranking arrays is a string. Return JSON only.',
            synthesis_context(native), limit_context=False, reserve=int(native["remediation_reserved"]),
            enforce_round_budget=True)
    pods = ordered_strings(synthesis.get("pod_order"), set(native["observed_pods"]))
    ordered = [*pods, *ordered_strings(synthesis.get("service_order"))]
    candidates = {entry["service"] for entry in [*native["fused_ranking"], *native["investigation"]]}
    order = list(dict.fromkeys(service for item in ordered
                              if (service := telemetry.service_name(item)) in candidates))
    termination = "completed" if order else "invalid_diagnosis"
    progress(f"Phase IV result target=service status={termination} services={len(order)} pods={len(pods)} "
             f"top_service={order[0] if order else None!r}")
    if not order:
        progress("Phase IV remediation skipped reason=no_ranked_service")
    native.update(diagnostic_evidence=synthesis, pod_order=pods,
                  remediation=remediation_agent(session, synthesis, native) if order else {})
    return order, native, termination


def domain_synthesis_prompt(rules):
    allowed = "\n".join(
        f"{layer} | {', '.join(predictions(layer))} | {', '.join(counterfactuals(layer))} | {', '.join(TYPES[layer])}"
        for layer in LAYERS)
    boundary_types = ", ".join(sorted(BOUNDARY_TYPES))
    return (
        ARBITRATION + '\n\n' + rules + '\n\n'
        'Assess each registered layer once. Use the exact short layer ID in assessments, layer_order and '
        'diagnoses. Write layer names only in explanations. '
        'For a supported assessment, rule_ids must contain only same-layer R IDs from the supported column. '
        'For a contradicted assessment, use only same-layer CF IDs from the contradicted column and cite '
        'a valid comparison. Both states require at least one rule ID. '
        'Describe additional rules and controls in explanation. Use state "unknown" and rule_ids=[] '
        'when coverage is insufficient.\n'
        'Cite evidence IDs verbatim from the top-level observations array. Supported or contradicted '
        'assessments and diagnoses each require citations. In layer_order rank only supported layers. '
        'Each diagnosis must use a ranked layer, an exact fault_type from its row with no layer prefix, '
        'and a nonempty explanation. '
        f'For these types cite a same-request comparison with channel="boundary": {boundary_types}. '
        'Use empty rankings if the evidence is insufficient.\n\n'
        'layer ID | supported rule_ids | contradicted rule_ids | fault_type\n' + allowed + '\n\n'
        'Check every value against the table before returning a single JSON object with this structure:\n'
        '{"assessments":[{"layer":"<layer ID>","state":"supported|unknown|contradicted","rule_ids":[],'
        '"evidence_ids":[],"explanation":"..."}],"layer_order":[],"diagnoses":[{"layer":"<layer ID>",'
        '"fault_type":"<type ID>","evidence_ids":[],"explanation":"..."}],'
        '"causal_chain":"...","ranking_rationale":"..."}')


def diagnose_failure_layers_types(telemetry, session, *, args):
    """MDOC/MAR adaptation: domain hypotheses in Phase III, direct ranking in IV."""
    rules = contract() + "\n\n" + type_contract(qualify_labels=False)
    native, status = discover_hypotheses(telemetry, session, args, domain_rules=rules)
    if status != "completed":
        return {"native_result": native, "termination": status}

    with progress_stage("Phase IV evidence_synthesis", "target=layers_and_types"):
        context = synthesis_context(native)
        payload = session.ask(
            "synthesis_failure_layers_types", domain_synthesis_prompt(rules), context, limit_context=False,
            reserve=int(native["remediation_reserved"]), enforce_round_budget=True)
    raw_layer_order, raw_fault_order = raw_fault_rankings(payload)
    by_layer = dict.fromkeys(LAYERS, context["observations"])
    layers, order = layer_assessments(payload, by_layer)
    diagnoses = type_diagnoses(payload, by_layer, order)
    valid = all(isinstance(payload.get(key), list) for key in ("assessments", "layer_order", "diagnoses"))
    excluded = [layer for layer, state in layers.items() if state.get("state") == "excluded"]
    unsupported = [layer for layer, state in layers.items() if state["support_state"] == "unknown"]
    diagnosis = {"layer_order": order, "fault_order": [f"{row['layer'].lower()}_{row['fault_type']}" for row in diagnoses],
                 "raw_layer_order": raw_layer_order, "raw_fault_order": raw_fault_order,
                 "diagnoses": diagnoses, "causal_chain": payload.get("causal_chain"),
                 "ranking_rationale": payload.get("ranking_rationale"),
                 "diagnostic_status": "Explained" if diagnoses else "Partial" if order else "Unexplained",
                 "unexplained_reason": None if order else (
                     "OutOfTaxonomy" if len(excluded) == len(LAYERS) else "InsufficientSupport")}
    termination = "completed" if valid else "invalid_diagnosis"
    progress(f"Phase IV result target=layers_and_types status={termination} "
             f"diagnostic_status={diagnosis['diagnostic_status']} layers={order!r} "
             f"fault_types={diagnosis['fault_order']!r} unexplained_reason={diagnosis['unexplained_reason']}")
    if not (valid and order):
        reason = "invalid_diagnosis" if not valid else "no_supported_layer"
        progress(f"Phase IV remediation skipped reason={reason}")
    native.update(diagnostic_evidence=payload,
                  remediation=remediation_agent(session, diagnosis, native) if valid and order else {})
    return {"native_result": native, "diagnosis": diagnosis, "layers": layers,
            "candidate_layers": order, "excluded_layers": excluded, "unsupported_layers": unsupported,
            "fault_domain_evidence": context["observations"], "termination": termination}
