"""Run OpenRCA on the shared MicroCEARCL samples and evaluation targets."""
from experiments.baselines.microcearcl_adapter import (
    BaselineAgent, ServiceObservationTools, json_object, ordered_strings, raw_fault_rankings,
)
from experiments.baselines.microcearcl_fault_domains import layer_assessments, type_diagnoses
from experiments.microcearcl.rules import BOUNDARY_TYPES, LAYERS
from experiments.microcearcl.service_io import SERVICE_DATASETS

from .controller import control_loop
from .observations import FaultDomainTools
from .progress import log_progress


name = "OpenRCA"


def variant(args):
    if args.dataset in SERVICE_DATASETS:
        return {"target": "services"}
    return {"target": "layers_and_types", "fault_domain_diagnosis": "controller_executor"}


def agent(backend, args, service_level):
    diagnose = diagnose_services if service_level else diagnose_domains
    return BaselineAgent(backend, args, service_level, diagnose, direct_domains=not service_level)


def diagnose_services(telemetry, session, _reserve):
    reader = ServiceObservationTools(telemetry.sample)
    native = control_loop(reader, session, service_level=True)
    payload = json_object(native["prediction"])
    raw_order = ordered_strings(payload.get("service_order"))
    order = [candidate for candidate in raw_order if telemetry.service_name(candidate)]
    status = native["stop_reason"] if native["stop_reason"] == "sandbox_error" else (
        "completed" if order else "invalid_diagnosis")
    log_progress(session, "diagnosis", status, stop_reason=native["stop_reason"],
                 raw_services=len(raw_order), matched_services=len(order))
    return order, native, status


def diagnose_domains(telemetry, session):
    reader = FaultDomainTools(telemetry.sample, session.context_budget)
    native = control_loop(reader, session, service_level=False)
    if native["stop_reason"] == "sandbox_error":
        log_progress(session, "diagnosis", "sandbox_error")
        return {"termination": "sandbox_error", "native_result": native,
                "fault_domain_evidence": list(reader.evidence())}

    payload = json_object(native["prediction"])
    raw_layers, raw_types = raw_fault_rankings(payload)
    observations = list(reader.evidence())
    by_layer = dict.fromkeys(LAYERS, observations)
    layers, order = layer_assessments(payload, by_layer)
    diagnoses = []
    for item in type_diagnoses(payload, by_layer, order):
        if item["fault_type"] in BOUNDARY_TYPES:
            cited = set(item["boundary_evidence_ids"])
            if not any(len(cited & group) >= 2 for group in reader.boundary_groups.values()):
                continue
        diagnoses.append(item)
    valid = all(isinstance(payload.get(key), list) for key in ("assessments", "layer_order", "diagnoses"))
    candidates = [layer for layer, state in layers.items() if state["support_state"] == "present"]
    excluded = [layer for layer, state in layers.items() if state.get("state") == "excluded"]
    unknown = [layer for layer, state in layers.items() if state["support_state"] == "unknown"]
    reason = None
    if not order:
        reason = ("OutOfTaxonomy" if len(excluded) == len(LAYERS)
                  else "CandidatesUnranked" if candidates else "InsufficientSupport")
    diagnosis = {
        "layer_order": order,
        "fault_order": [f"{item['layer'].lower()}_{item['fault_type']}" for item in diagnoses],
        "raw_layer_order": raw_layers, "raw_fault_order": raw_types,
        "diagnoses": diagnoses, "causal_chain": payload.get("causal_chain"),
        "ranking_rationale": payload.get("ranking_rationale"),
        "diagnostic_status": "Explained" if diagnoses else "Partial" if order else "Unexplained",
        "unexplained_reason": reason,
    }
    termination = "completed" if valid else "invalid_diagnosis"
    log_progress(session, "diagnosis", termination, stop_reason=native["stop_reason"],
                 diagnostic_status=diagnosis["diagnostic_status"], observations=len(observations),
                 raw_layers=len(raw_layers), matched_layers=len(order),
                 raw_types=len(raw_types), matched_types=len(diagnoses))
    return {
        "termination": termination, "native_result": native,
        "diagnosis": diagnosis, "layers": layers, "candidate_layers": candidates,
        "excluded_layers": excluded, "unsupported_layers": unknown, "fault_domain_evidence": observations,
    }
