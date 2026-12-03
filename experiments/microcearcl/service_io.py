"""Label discovery and namespace selection for the MicroCERCL benchmark."""
import csv
import re
from pathlib import Path

from eval_utils import parse_labels

from .io import Case, load_sample

NAMESPACES = {
    "bookinfo_chaos": "bookinfo",
    "hipster_chaos": "hipster",
    "sock_shop_chaos": "cloud-sock-shop",
}
SERVICE_DATASETS = {"bookinfo": "bookinfo_chaos", "hipster": "hipster_chaos", "sock_shop": "sock_shop_chaos"}
SERVICE_TOPOLOGY_MODES = ("cloud", "edge", "unrecorded")
LEGACY_KINDS = {"cpu": "cpu_load", "mem": "mem_load", "net": "net_latency"}
BOOKINFO_SERVICES = {"details": "details-v1", "productpage": "productpage-v1", "ratings": "ratings-v1"}
METRIC_FILES = ("success_rate.csv", "latency.csv", "svc_qps.csv", "svc_metric.csv")
DNS_NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?")


def legacy_labels(parent, application):
    if application not in NAMESPACES:
        return {}
    labels = set()
    for file in sorted(parent.glob("*_label.txt")):
        prefix = re.escape(file.stem.removesuffix("_label"))
        labels.update(re.findall(rf"^{prefix}_(cpu_load|mem_load|net_latency)_(\d+)[ \t]*\r?$",
                                 file.read_text(encoding="utf-8"), re.MULTILINE))
    result = {}
    for sample in sorted(parent.iterdir()):
        match = re.fullmatch(r"(cloud|edge)(?:-\d+)?_.*_(cpu|mem|net)_(\d+)", sample.name)
        if not match or not sample.is_dir():
            continue
        zone, short_kind, index = match.groups()
        kind = LEGACY_KINDS[short_kind]
        if (kind, index) not in labels:
            continue
        service = parent.name
        if application == "bookinfo_chaos":
            service = BOOKINFO_SERVICES.get(service, service)
        elif application == "sock_shop_chaos":
            # The deployed Kubernetes service includes a generated suffix.
            deployed = re.search(rf"(?:^|_){re.escape(service)}-[a-z0-9]{{5}}(?=_)", sample.name)
            if deployed:
                service = deployed.group(0).lstrip("_")
        result[sample.name] = {"service": service, "fault_type": kind, "topology_mode": zone,
                               "namespace": NAMESPACES[application]}
    return result


def discover_services(root, application=None, topology_modes=None, fault_modes=None):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"数据根目录不存在：{root}")
    cases = {}
    for parent in sorted({file.parent for file in root.rglob("*_label.txt")}):
        directory_app = next((part for part in reversed(parent.parts) if part in NAMESPACES), None)
        if application and directory_app and directory_app != application:
            continue
        app = directory_app or application
        labels = legacy_labels(parent, app)
        for name, label in parse_labels(str(parent)).items():
            labels[name] = {**labels.get(name, {}), **label}
        for name, label in sorted(labels.items()):
            if Path(name).name != name or name in (".", "..") or not label.get("service"):
                continue
            path = parent / name
            if not path.is_dir():
                continue
            namespace = label.get("namespace") or NAMESPACES.get(app)
            if not namespace or not DNS_NAME.fullmatch(namespace):
                raise ValueError(f"缺少或无效的标签命名空间：{path}")
            case = Case(name, path, label.get("topology_mode") or "unrecorded",
                        label.get("persistence") or "unrecorded", label.get("load") or "unrecorded",
                        label, namespace, app or namespace)
            if topology_modes is not None and case.topology_mode not in topology_modes:
                continue
            if fault_modes is not None and case.fault_mode not in fault_modes:
                continue
            key = path.resolve()
            if key in cases and (cases[key].label != label or cases[key].namespace != namespace):
                raise ValueError(f"重复的服务标签冲突：{path}")
            cases[key] = case
    return list(cases.values())


def load_service_sample(path, namespace, baseline=None):
    if not namespace or not DNS_NAME.fullmatch(namespace):
        raise ValueError("服务级样本需要有效的命名空间")
    sample = load_sample(path, baseline=baseline, namespace=namespace, metric_trace_only=True)
    if not (sample.path / namespace).is_dir():
        raise ValueError(f"样本缺少标签命名空间：{namespace}")
    names = set(sample.cache["services"])
    for name in METRIC_FILES:
        file = sample.ns("metrics") / name
        if file.is_file():
            with file.open(encoding="utf-8-sig", newline="") as handle:
                names.update(c.split("&", 1)[0] for c in next(csv.reader(handle), ())
                             if c and c != "timestamp")
    sample.cache["services"] = sorted(names)
    return sample
