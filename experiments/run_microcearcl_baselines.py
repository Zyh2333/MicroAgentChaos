"""Run GALA+ or RCLAgent-V2 against the five MicroCEARCL datasets."""
import importlib
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.microcearcl import run

METHODS = {"gala": "GALA", "rclagent-v2": "RCLAgent-V2"}


def parser():
    ap = run.parser(description=__doc__, comparison=True)
    ap.set_defaults(timeout=None)
    ap.add_argument("--method", type=str.lower, choices=METHODS, required=True)
    gala = ap.add_argument_group("GALA+", "候选融合和最终诊断综合的推理预算为 --max-tokens 的一半（向下取整）")
    # GALA+ paper, §5.1: https://arxiv.org/html/2608.08968v1#S5.SS1
    gala.add_argument("--gala-branches", type=int, default=6)
    gala.add_argument("--gala-neighbor-batch", type=int, default=2)
    gala.add_argument("--gala-confidence", type=float, default=0.6)
    rcl_config = importlib.import_module("experiments.baselines.RCLAgent-V2.config")
    rcl = ap.add_argument_group(
        "RCLAgent-V2", "--max-rounds 和 --max-tool-calls 按 span Agent 单独计数，推理预算为 --max-tokens 的一半（向下取整）")
    rcl.add_argument("--rcl-trace-limit", type=int, default=5,
                     help="每个样本的候选 trace 数量上限（默认 %(default)s）")
    rcl.add_argument("--rcl-span-limit", type=int, default=50,
                     help="每个样本在全部选中 trace 中保留的 span 总数上限（默认 %(default)s）")
    rcl.add_argument("--rcl-max-parallel", type=int, default=rcl_config.MAX_AGENT_PARALLEL,
                     help="每条 trace 的 Dedicated Agent 并发上限，默认读取上游 MAX_AGENT_PARALLEL（%(default)s）")
    return ap


def main(argv=None, *, backend_factory=None):
    ap = parser()
    args = ap.parse_args(argv)
    if args.timeout is None:
        args.timeout = 300
    run.validate_args(ap, args)
    if min(args.context_budget, args.gala_branches, args.gala_neighbor_batch,
           args.rcl_max_parallel) <= 0:
        ap.error("上下文、分支、邻居批量和并发预算必须为正整数")
    if args.rcl_trace_limit <= 0:
        ap.error("--rcl-trace-limit 必须为正整数")
    if args.rcl_span_limit <= 0:
        ap.error("--rcl-span-limit 必须为正整数")
    if args.backend == "llm" and args.max_tokens < 2:
        ap.error("--max-tokens 至少为 2，以便为推理和正文分配预算")
    if not 0 <= args.gala_confidence <= 1:
        ap.error("--gala-confidence 必须在 [0, 1] 范围内")
    method = importlib.import_module(f"experiments.baselines.{METHODS[args.method]}.adapter")
    return run.run_batch(args, backend_factory=backend_factory, baseline_method=method)


if __name__ == "__main__":
    main()
