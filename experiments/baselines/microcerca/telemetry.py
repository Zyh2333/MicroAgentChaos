"""Read the released metrics and reproduce the offline topology collector."""
from collections import defaultdict
import re

import networkx as nx
import pandas as pd
from sklearn.preprocessing import normalize

from .config import TIME_WINDOW

# The fourth namespace is background telemetry in the upstream mixed deployment.
NAMESPACES = ("bookinfo", "hipster", "cloud-sock-shop", "horsecoder-test")
METRICS = ("call", "latency", "svc_qps", "success_rate", "instance")
CENTERS = {
    "izbp16opgy3xucvexwqp9dz": "cloud",
    "izbp193ioajdcnpofhlr1hz": "cloud",
    "izbp1gwb52uyj3g0wn52lez": "cloud",
    "izbp1gwb52uyj3g0wn52lfz": "cloud",
    "server-1": "edge-1",
    "server-2": "edge-1",
    "server-3": "edge-2",
    "dell2018": "edge-2",
}
LABEL_KIND = {"cpu": "cpu_load", "mem": "mem_load", "net": "net_latency"}


def timestamp(value, zone="UTC"):
    return int(pd.Timestamp(value).tz_localize(zone).timestamp())


def injection_window(path):
    """Recover the released time window from injection start/end metadata."""
    match = re.search(r"_(cpu|mem|net)_(\d+)$", path.name)
    if not match:
        return None
    kind, index = match.groups()
    for file in sorted(path.parent.glob("*_label.txt")):
        target = f"{file.stem.removesuffix('_label')}_{LABEL_KIND[kind]}_{index}"
        selected = False
        start = None
        for line in file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if re.fullmatch(r".+_(?:cpu_load|mem_load|net_latency)_\d+", line):
                selected = line == target
                start = None
            elif selected and "start create" in line:
                start = timestamp(line[:19], "Asia/Shanghai")
            elif selected and start is not None and "finish delete" in line:
                end = timestamp(line[:19], "Asia/Shanghai")
                if end >= start:
                    margin = (TIME_WINDOW - 180) // 2
                    return start - margin, end + margin
    return None


def read_csv(path):
    frame = pd.read_csv(path, low_memory=False)
    times = pd.to_datetime(frame.pop("timestamp"), utc=True, format="mixed", errors="coerce")
    valid = times.notna()
    frame = frame.loc[valid].copy()
    frame.index = pd.Index(times[valid].astype("int64") // 10**9, name="timestamp")
    return frame.sort_index(kind="stable")


def read_metrics(path):
    frame = read_csv(path)
    return frame.apply(pd.to_numeric, errors="coerce").loc[lambda df: ~df.index.duplicated()]


def normalize_series(series):
    values = normalize(series.fillna(0).to_numpy().reshape(-1, 1), axis=0)
    return pd.Series(values[:, 0])


def node_centers(metrics):
    centers = dict(CENTERS)
    for column in metrics.columns:
        if column.startswith("(node)"):
            name = column.removeprefix("(node)").rsplit("_", 1)[0].removesuffix("_edge")
            centers.setdefault(name, "unrecorded")
    return centers


def read_topology(path, centers):
    """Build service calls, workload membership and host placement per timestamp."""
    snapshots = {}
    for stamp, rows in read_csv(path).dropna(subset=["source", "destination"]).groupby(level=0):
        graph = nx.DiGraph()
        placements = []
        for source, target in rows[["source", "destination"]].itertuples(index=False, name=None):
            if target in centers:
                placements.append((source, target))
            else:
                graph.add_node(source, type="svc", center="svc-none")
                graph.add_node(target, type="svc", center="svc-none")
                graph.add_edge(source, target)
        services = tuple(graph.nodes)
        for pod, host in placements:
            center = centers[host]
            graph.add_node(pod, type="instance", center=center)
            graph.add_node(host, type="node", center=center)
            graph.add_edges_from(((pod, host), (host, pod)))
            for service in services:
                if pod.startswith(service + "-"):
                    graph.add_edges_from(((service, pod), (pod, service)))
        snapshots[int(stamp)] = graph
    return snapshots


def topology_windows(snapshots, start, end):
    """Split when the number of nodes changes in any namespace, as upstream."""
    boundaries = {end + 1}
    for namespace in snapshots.values():
        last_count = 0
        for stamp, graph in namespace.items():
            if start <= stamp <= end and graph.number_of_nodes() != last_count:
                boundaries.add(stamp)
                last_count = graph.number_of_nodes()
    ordered = sorted(boundaries)
    return zip(ordered, ordered[1:])


def normalized_features(frame, start, stop, timestamps):
    window = frame.loc[start:stop - 1].fillna(0)
    if window.empty:
        return window
    values = normalize(window.to_numpy(), axis=0)
    return pd.DataFrame(values, index=window.index, columns=window.columns).reindex(timestamps, fill_value=0)


def split_features(frame, node_type):
    """Group normalized columns by entity, retaining upstream metric order."""
    by_node = defaultdict(list)
    for column in frame:
        if node_type == "svc":
            node, sep, metric = column.partition("&")
        elif node_type == "instance":
            node, sep, metric = column.rpartition("_")
        else:
            match = re.fullmatch(r"\(node\)(.+?)_(edge_network|network|cpu|memory)", column)
            if not match:
                continue
            node, metric = match.groups()
            sep = "_"
        if sep:
            by_node[node].append((column, metric))
    for node, columns in by_node.items():
        values = frame[[name for name, _ in columns]].copy()
        values.columns = [metric for _, metric in columns]
        yield node, values.loc[:, ~values.columns.duplicated()]
