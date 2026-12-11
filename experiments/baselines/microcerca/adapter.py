"""Expose the migrated MicroCERCA model through the traditional baseline runner."""
from time import perf_counter

from threadpoolctl import threadpool_limits

from .localize import localize
import torch

name = "MicroCERCA"
SEED = 0


def variant(args):
    return {"implementation": "MicroCERCA_release@4d39b92", "seed": SEED}


def agent(backend, args, service_level):
    return MicroCERCAAgent()


def log_evaluation(row, event_sink):
    event_sink("evaluation", {"true_service": row["gt"], "fault_type": row["fault"],
                              "labeled_root_cause": row["root_cause"] or None,
                              "predicted_service": row["top1"], "true_service_rank": row["service_rank"],
                              "termination": row["termination"]})


class MicroCERCAAgent:
    def diagnose(self, sample, *, checkpoint, event_sink):
        def report(event, payload, message):
            event_sink(event, payload)
            print(f"[MicroCERCA] {message}", flush=True)

        started = perf_counter()
        report("session_start", {"sample": sample.path.name, "namespace": sample.namespace, "device": "cpu",
                                 "seed": SEED, "upstream": "MicroCERCA_release@4d39b92",
                                 "telemetry_warnings": list(sample.warnings)},
               f"sample {sample.path.name}, namespace={sample.namespace}, device=cpu, seed={SEED}")
        torch.set_num_threads(1)
        with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            nodes, services, windows = localize(sample.path, sample.namespace, sample.cache["services"], report)
        node_ranking = [{"rank": rank, "node": node, "score": score}
                        for rank, (node, score) in enumerate(nodes, 1)]
        service_ranking = [{"rank": rank, **service} for rank, service in enumerate(services, 1)]
        order = [entry["service"] for entry in service_ranking]
        diagnosis = {"service_order": order, "diagnostic_status": "completed" if order else "Unexplained"}
        if not order:
            diagnosis["unexplained_reason"] = "No scored nodes mapped to services in the dataset namespace."
        top_node = next(iter(node_ranking), None)
        top_service = next(iter(service_ranking), None)
        candidates = ", ".join(f"{item['rank']}. {item['service']}={item['score']:.6g} (node={item['source_node']})"
                               for item in service_ranking) or "none"
        report("root_cause_ranking", {"predicted_service": top_service, "top_raw_node": top_node,
                                      "service_ranking": service_ranking, "node_ranking": node_ranking},
               f"root-cause service ranking: {candidates}")
        result = {
            "stage": "baseline", "termination": "completed", "diagnosis": diagnosis,
            "candidate_layers": order, "timing": {"localize": perf_counter() - started},
            "telemetry_warnings": list(sample.warnings),
            "native_result": {
                "node_ranking": node_ranking,
                "service_ranking": service_ranking,
                "windows": windows,
            },
        }
        event_sink("session_end", {"termination": result["termination"], "diagnosis": diagnosis})
        return result
