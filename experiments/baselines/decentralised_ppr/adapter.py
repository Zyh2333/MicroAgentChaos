"""Expose Decentralised PPR through the shared MicroCEARCL batch runner."""

from time import perf_counter

from threadpoolctl import threadpool_limits

from .localize import localize

name = "DecentralisedPPR"


def variant(args):
    return {"implementation": "efficient_rcl_framework"}


def agent(backend, args, service_level):
    return DecentralisedPPRAgent()


class DecentralisedPPRAgent:
    def diagnose(self, sample, *, checkpoint, event_sink):
        started = perf_counter()
        with threadpool_limits(limits=1):
            ranking = localize(sample.path, sample.namespace)
        elapsed = perf_counter() - started
        order = [service for service, _ in ranking]
        diagnosis = {"service_order": order, "diagnostic_status": "completed" if order else "Unexplained"}
        result = {
            "stage": "baseline", "termination": "completed", "diagnosis": diagnosis,
            "candidate_layers": order, "timing": {"localize": elapsed},
            "telemetry_warnings": list(sample.warnings),
            "native_result": {"ranking": [{"service": service, "score": score} for service, score in ranking]},
        }
        event_sink("session_end", {"termination": result["termination"], "diagnosis": diagnosis})
        return result
