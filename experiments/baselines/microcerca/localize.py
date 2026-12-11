"""MicroCERCA's offline anomaly detection, topology stack and per-case training."""
from collections import defaultdict
from datetime import datetime, timezone
from time import perf_counter

from agent_rca import _node_to_service

from .anomaly_detection import detect_anomalies
from .config import ANOMALY_THRESHOLD, STEP, TIME_WINDOW
from .graph import get_hg
from .model import train
from .telemetry import (METRICS, NAMESPACES, injection_window, node_centers, normalized_features,
                        read_metrics, read_topology, split_features, topology_windows)


def metric_directories(path, target):
    namespaces = dict.fromkeys((*NAMESPACES, target))
    directories = {name: path / name / "metrics" for name in namespaces}
    return {name: directory for name, directory in directories.items()
            if (directory / "graph.csv").is_file() or name == target}


def merge_graphs(graphs):
    merged = graphs[0].copy()
    for graph in graphs[1:]:
        merged.add_nodes_from(graph.nodes(data=True))
        merged.add_edges_from(graph.edges)
    return merged


def feature_order(metrics, node_metrics):
    order = {"svc": {}, "instance": {}, "node": {}}
    for frames in metrics.values():
        for kind, frame in [("svc", frames["latency"]), ("instance", frames["instance"])]:
            for _, values in split_features(frame.iloc[:0], kind):
                order[kind].update(dict.fromkeys(values.columns))
    for _, values in split_features(node_metrics.iloc[:0], "node"):
        order["node"].update(dict.fromkeys(values.columns))
    return {kind: list(columns) for kind, columns in order.items()}


def build_stack(snapshots, metrics, nodes, reference, metric_order, start, end, report):
    started = perf_counter()
    anomalies = defaultdict(list)
    detection = {}
    for namespace, frames in metrics.items():
        window = {name: frame.loc[start:end] for name, frame in frames.items()}
        found = detect_anomalies(window, ANOMALY_THRESHOLD)
        detection[namespace] = {"rows_by_metric": {name: len(frame) for name, frame in window.items()},
                                "anomaly_timestamps": {node: sorted(set(times)) for node, times in found.items()}}
        for node, timestamps in found.items():
            anomalies[node].extend(timestamps)
    anomaly_nodes = sorted(anomalies)
    elapsed = perf_counter() - started
    names = ", ".join(anomaly_nodes) or "none"
    report("anomaly_detection", {"start": start, "end": end, "algorithm": "Birch",
                                  "threshold": ANOMALY_THRESHOLD, "namespaces": detection, "seconds": elapsed},
           f"Birch found {len(anomaly_nodes)} anomalous node(s) in {elapsed:.2f}s: {names}")

    started = perf_counter()
    stack = {}
    segments = []
    for begin, stop in topology_windows(snapshots, start, end):
        timestamps = reference.loc[begin:stop - 1].index
        if timestamps.empty:
            continue
        graphs = []
        features = {"svc": {}, "instance": {}, "node": {}}
        for namespace, timeline in snapshots.items():
            observed = [graph for stamp, graph in timeline.items() if begin <= stamp < stop]
            if not observed:
                continue
            graph = merge_graphs(observed)
            graphs.append(graph)
            for kind, file in [("svc", "latency"), ("instance", "instance")]:
                frame = normalized_features(metrics[namespace][file], begin, stop, timestamps)
                if not frame.empty:
                    features[kind].update((node, values) for node, values in split_features(frame, kind)
                                          if node in graph)
        if not graphs:
            continue
        node_frame = normalized_features(nodes, begin, stop, timestamps)
        if not node_frame.empty:
            features["node"].update(split_features(node_frame, "node"))
        graph = merge_graphs(graphs)
        graph.remove_nodes_from([node for node, attrs in graph.nodes(data=True)
                                 if node not in features[attrs["type"]]])
        graph.remove_nodes_from([node for node, degree in graph.degree() if not degree])
        if graph.number_of_edges() == 0:
            continue
        # Each topology segment uses the anomalies detected in its whole KPI window.
        active_anomalies = {node: sorted({t for t in times if begin <= t < stop})
                            for node, times in anomalies.items()}
        item = get_hg(graph, active_anomalies, features, metric_order, timestamps)
        stack[f"{begin}-{stop - 1}"] = item
        hg = item.hetero_graph
        segments.append({"start": begin, "end": stop - 1, "timestamps": len(timestamps),
                         "nodes": {kind: hg.num_nodes(kind) for kind in hg.ntypes},
                         "edges": {relation[1]: hg.num_edges(relation) for relation in hg.canonical_etypes},
                         "anomalous_nodes_on_graph": sorted(item.anomaly_name)})
    elapsed = perf_counter() - started
    report("topology_stack", {"start": start, "end": end, "segments": segments, "feature_channels": metric_order,
                              "seconds": elapsed},
           f"built {len(stack)} dynamic graph(s) in {elapsed:.2f}s, "
           f"nodes per graph={[sum(segment['nodes'].values()) for segment in segments]}, "
           f"edges per graph={[sum(segment['edges'].values()) for segment in segments]}")
    return stack, {node: i for i, node in enumerate(anomaly_nodes)}


def localize(path, namespace, services, report):
    started = perf_counter()
    directories = metric_directories(path, namespace)
    node_metrics = read_metrics(path / "node" / "node.csv")
    centers = node_centers(node_metrics)
    metrics = {name: {metric: read_metrics(folder / f"{metric}.csv") for metric in METRICS}
               for name, folder in directories.items()}
    snapshots = {name: read_topology(folder / "graph.csv", centers) for name, folder in directories.items()}
    reference = metrics.get("hipster", metrics[namespace])["latency"]
    if reference.empty:
        raise ValueError("MicroCERCA requires timestamped latency metrics")
    injected = injection_window(path)
    start, end = injected or (int(reference.index[0]), int(reference.index[-1]))
    source = "injection timing" if injected else "observed latency timestamps"
    order = feature_order(metrics, node_metrics)
    target = metrics[namespace]
    target_services = set(services)
    target_services.update(node for node, _ in split_features(target["latency"].iloc[:0], "svc"))
    target_services.update(_node_to_service(node) for node, _ in split_features(target["instance"].iloc[:0], "instance"))
    elapsed = perf_counter() - started
    report("telemetry_loaded", {"namespace": namespace, "metrics": list(METRICS), "start": start, "end": end,
                                "window_source": source, "candidate_services": sorted(target_services),
                                "topology_snapshots": {name: len(timeline) for name, timeline in snapshots.items()},
                                "node_metric_rows": len(node_metrics), "seconds": elapsed},
           f"loaded telemetry for {', '.join(directories)} in {elapsed:.2f}s, "
           f"target namespace={namespace}, candidate services={len(target_services)}")

    scores = defaultdict(float)
    windows = []
    for begin in range(start, end + 1, TIME_WINDOW + STEP):
        stop = min(begin + TIME_WINDOW, end)
        begin_utc = datetime.fromtimestamp(begin, timezone.utc).isoformat()
        end_utc = datetime.fromtimestamp(stop, timezone.utc).isoformat()
        report("analysis_window", {"start": begin, "end": stop, "start_utc": begin_utc, "end_utc": end_utc},
               f"analysis window {begin_utc} to {end_utc} ({source})")
        stack, anomaly_index = build_stack(snapshots, metrics, node_metrics, reference, order, begin, stop, report)
        if not stack:
            report("window_skipped", {"start": begin, "end": stop, "reason": "no_usable_topology"},
                   "skipped window because it has no usable topology graph")
            continue
        ranking, training = train(stack, anomaly_index, report)
        for node, score in ranking:
            scores[node] += score
        windows.append({"start": begin, "end": stop, **training,
                        "topology_windows": list(stack), "anomalies": list(anomaly_index)})

    ranking = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    service_ranking = {}
    for node, score in ranking:
        service = node if node in target_services else _node_to_service(node)
        if service in target_services:
            service_ranking.setdefault(service, {"service": service, "score": score, "source_node": node})
    return ranking, list(service_ranking.values()), windows
