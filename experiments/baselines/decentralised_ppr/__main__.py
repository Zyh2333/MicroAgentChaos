"""Run the Decentralised PPR baseline on the three MicroCERCL datasets."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from eval_utils import _topk_metrics
from experiments.microcearcl.io import ROOT, write_json
from experiments.microcearcl.service_io import SERVICE_DATASETS, discover_services

from .localize import localize


def run_dataset(dataset, root, output, limit):
    application = SERVICE_DATASETS[dataset]
    if (root / application).is_dir():
        root /= application
    cases = discover_services(root, application)[:limit]
    if not cases:
        raise ValueError(f"No labelled {dataset} cases in {root}")

    print(f"{dataset}: running {len(cases)} cases", flush=True)
    rows = []
    for case in cases:
        ranking = localize(case.path, case.namespace)
        target = case.label["service"]
        rank = next((i for i, (service, _) in enumerate(ranking, start=1) if service == target), 0)
        rows.append({
            "sample": str(case.path.relative_to(root)),
            "namespace": case.namespace,
            "topology_mode": case.topology_mode,
            "fault_type": case.label.get("fault_type"),
            "target": target,
            "rank": rank,
            "ranking": [{"service": service, "score": score} for service, score in ranking],
        })

    acc, avg = _topk_metrics(rows, "rank")
    path = output / f"{dataset}.json"
    write_json(path, {"dataset": dataset, "cases": len(rows), "acc": acc, "avg": avg, "samples": rows})
    print(f"{dataset}: ACC@1={acc[1]:.3f} ACC@3={acc[3]:.3f} AVG@5={avg[5]:.3f}  {path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *SERVICE_DATASETS, "sockshop"), default="all")
    parser.add_argument("--root", type=Path, default=ROOT / "benchmark/data/MicroCERCL/abnormal")
    parser.add_argument("--output", type=Path, default=ROOT / "output/decentralised_ppr",
                        help="Directory for per-dataset JSON results")
    parser.add_argument("--limit", type=int, help="Maximum cases per dataset")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    dataset = "sock_shop" if args.dataset == "sockshop" else args.dataset
    datasets = tuple(SERVICE_DATASETS) if dataset == "all" else (dataset,)
    with threadpool_limits(limits=1):
        for dataset in datasets:
            run_dataset(dataset, args.root, args.output, args.limit)


if __name__ == "__main__":
    main()
