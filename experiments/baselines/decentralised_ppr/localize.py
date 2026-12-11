"""MicroCERCL attribute graph and cluster-local PPR with edge-cut handling."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import re

import numpy as np
import pandas as pd

from .metrics import anomalous_columns, read_metrics


HOST_METRIC = re.compile(r"\(node\)(.+?)_(?:edge_network|network|cpu|memory)$")
POD_SUFFIX = re.compile(r"-[a-z0-9]{6,10}-[a-z0-9]{5}$")
SERVICE_METRICS = ("latency", "svc_metric", "svc_qps", "success_rate")
Node = tuple[str, str]  # Namespace and pod or service name.


@dataclass
class AttributeGraph:
    services: dict[Node, str] = field(default_factory=dict)
    hosts: dict[Node, str] = field(default_factory=dict)
    seeds: dict[Node, int] = field(default_factory=dict)
    calls: dict[tuple[Node, Node], int] = field(default_factory=dict)


def _add_application(graph, directory, hosts, anomalous_hosts):
    namespace = directory.name
    metrics = directory / "metrics"
    topology = pd.read_csv(metrics / "graph.csv", usecols=["source", "destination"]).dropna()
    deployments = defaultdict(Counter)
    calls = set()
    for (source, target), count in topology.value_counts().items():
        if target in hosts:
            deployments[source][target] = count
        else:
            calls.add((source, target))

    service_counts = Counter()
    service_names = set()
    for filename in SERVICE_METRICS:
        frame = read_metrics(metrics / f"{filename}.csv")
        service_names.update(column.split("&", 1)[0] for column in frame.columns)
        service_counts.update(column.split("&", 1)[0] for column in anomalous_columns(frame))

    instance = read_metrics(metrics / "instance.csv")
    pods = set(deployments) | {column.split("_", 1)[0] for column in instance.columns}
    pod_counts = Counter(column.split("_", 1)[0] for column in anomalous_columns(instance))
    service_names.update(node for edge in calls for node in edge if node not in pods)

    replicas = defaultdict(list)
    for pod in sorted(pods):
        candidate = pod.rsplit("-", 2)[0]
        if pod in service_names:
            service = pod
        elif candidate in service_names:
            service = candidate
        else:
            service = POD_SUFFIX.sub("", pod)
        replicas[service].append(pod)
        graph.services[namespace, pod] = service
        if deployments[pod]:
            graph.hosts[namespace, pod] = deployments[pod].most_common(1)[0][0]
    for service in sorted(service_names - replicas.keys()):
        replicas[service].append(service)
        graph.services[namespace, service] = service

    resource_anomaly = bool(anomalous_columns(read_metrics(metrics / "resource.csv")))
    for service, instances in replicas.items():
        for pod in instances:
            key = (namespace, pod)
            score = service_counts[service] + pod_counts[pod]
            if score:
                score += int(graph.hosts.get(key) in anomalous_hosts) + int(resource_anomaly)
            graph.seeds[key] = score

    call_counts = Counter(
        tuple(column.rsplit("&", 1)[0].split("_", 1))
        for column in anomalous_columns(read_metrics(metrics / "call.csv"))
    )
    for source, target in sorted(calls):
        sources = [source] if source in pods else replicas[source]
        targets = [target] if target in pods else replicas[target]
        weight = call_counts[source, target]
        for caller in sources:
            for callee in targets:
                edge = ((namespace, caller), (namespace, callee))
                graph.calls[edge] = max(graph.calls.get(edge, 0), weight)


def _cluster_nodes(graph):
    """Start with co-location, assign unplaced nodes, then merge the busiest pair."""
    clusters = graph.hosts.copy()
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for caller, callee in graph.calls:
        outgoing[caller].append(callee)
        incoming[callee].append(caller)

    pending = sorted(graph.services.keys() - clusters.keys())
    while pending:
        assigned = []
        for node in pending:
            candidates = [clusters[n] for n in incoming[node] if n in clusters]
            if not candidates:
                candidates = [clusters[n] for n in outgoing[node] if n in clusters]
            if candidates:
                clusters[node] = Counter(sorted(candidates)).most_common(1)[0][0]
                assigned.append(node)
        if not assigned:
            # Seed each remaining disconnected component and continue propagating.
            node = pending[0]
            clusters[node] = "/".join(node)
            assigned.append(node)
        pending = sorted(set(pending) - set(assigned))

    traffic = Counter(
        tuple(sorted((clusters[caller], clusters[callee])))
        for caller, callee in graph.calls
        if clusters[caller] != clusters[callee]
    )
    if traffic and len(set(clusters.values())) > 2:
        keep, merge = min(traffic, key=lambda pair: (-traffic[pair], pair))
        clusters = {node: keep if cluster == merge else cluster for node, cluster in clusters.items()}
    return clusters


def _ppr(transition, seeds):
    if not seeds.any():
        return seeds
    row_sums = transition.sum(axis=1, keepdims=True)
    np.divide(transition, row_sums, out=transition, where=row_sums != 0)
    seeds = seeds / seeds.sum()
    ranks = seeds.copy()
    for _ in range(100):
        updated = 0.85 * (transition.T @ ranks) + 0.15 * seeds
        updated /= updated.sum()
        if np.abs(updated - ranks).sum() < 1e-6:
            return updated
        ranks = updated
    return ranks


def _rank_clusters(graph, clusters):
    local_nodes = defaultdict(list)
    for node, cluster in sorted(clusters.items()):
        local_nodes[cluster].append(node)
    local_edges = defaultdict(list)
    remote_clusters = defaultdict(set)
    for (caller, callee), weight in graph.calls.items():
        source, target = clusters[caller], clusters[callee]
        if source == target:
            local_edges[source].append((caller, callee, weight))
        elif weight > 1:  # Notebook 7 triggers an edge cut with at least two anomalous percentiles.
            remote_clusters[source].add(target)
            remote_clusters[target].add(source)
            local_edges[source].append((caller, target, weight))
            local_edges[target].append((source, callee, weight))

    means = {}
    for cluster, nodes in local_nodes.items():
        nonzero = [graph.seeds[node] for node in nodes if graph.seeds[node] > 0]
        means[cluster] = sum(nonzero) / len(nonzero) if nonzero else 0.0

    local_scores = {}
    received_mass = Counter()
    for cluster, nodes in local_nodes.items():
        world_nodes = sorted(remote_clusters[cluster])
        entities = [*nodes, *world_nodes]
        indices = {node: index for index, node in enumerate(entities)}
        transition = np.zeros((len(entities), len(entities)))
        for source, target, weight in local_edges[cluster]:
            transition[indices[source], indices[target]] += weight
        seeds = np.array([graph.seeds[node] for node in nodes] + [means[peer] for peer in world_nodes])
        ranks = _ppr(transition, seeds)
        if ranks.any():
            local_scores[cluster] = dict(zip(nodes, ranks[:len(nodes)]))
            for peer in world_nodes:
                received_mass[peer] += ranks[indices[peer]]

    # Each neighbour contributes its world-node mass times the recipient's local rank.
    return {
        node: float(score) * (1 + received_mass[cluster]) / len(local_scores)
        for cluster, scores in local_scores.items()
        for node, score in scores.items()
        if score > 0
    }


def localize(path, namespace):
    """Rank services in the requested namespace using all observed workloads."""
    applications = [directory for directory in sorted(path.iterdir())
                    if (directory / "metrics/graph.csv").is_file()]
    if not any(directory.name == namespace for directory in applications):
        raise ValueError(f"Missing {namespace}/metrics/graph.csv in {path}")
    node_metrics = read_metrics(path / "node/node.csv")
    host_columns = {column: match[1] for column in node_metrics.columns
                    if (match := HOST_METRIC.fullmatch(column))}
    anomalous_hosts = {host_columns[column] for column in anomalous_columns(node_metrics)
                       if column in host_columns}

    graph = AttributeGraph()
    for directory in applications:
        _add_application(graph, directory, set(host_columns.values()), anomalous_hosts)
    scores = _rank_clusters(graph, _cluster_nodes(graph))
    service_scores = defaultdict(float)
    for node, score in scores.items():
        if node[0] == namespace:
            service = graph.services[node]
            service_scores[service] = max(service_scores[service], score)
    return sorted(service_scores.items(), key=lambda item: (-item[1], item[0]))
