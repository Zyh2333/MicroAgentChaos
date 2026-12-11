"""Dynamic heterogeneous graph stack adapted from MicroCERCA_release (Apache-2.0)."""
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum
import os

os.environ.setdefault("DGLBACKEND", "pytorch")

from dgl import DGLHeteroGraph, heterograph
import numpy as np
import torch


class NodeType(Enum):
    SVC = "svc"
    POD = "instance"
    NODE = "node"


class EdgeType(Enum):
    SVC_CALL_EDGE = "svc-svc_call-svc"
    INSTANCE_NODE_EDGE = "instance-instance_locate-node"
    NODE_INSTANCE_EDGE = "node-node_impact-instance"
    INSTANCE_INSTANCE_EDGE = "instance-instance_call-instance"
    SVC_INSTANCE_EDGE = "svc-load_balance-instance"
    INSTANCE_SVC_EDGE = "instance-flow_entrance-svc"


RELATIONS = {
    (source, target): (source, edge.value, target)
    for edge in EdgeType
    for source, _, target in [edge.value.split("-")]
}


@dataclass
class GraphIndex:
    index: dict[str, dict[str, int]]


@dataclass
class HeteroWithGraphIndex:
    hetero_graph: DGLHeteroGraph
    hetero_graph_index: GraphIndex
    center_type_name: dict
    anomaly_name: dict
    anomaly_time_series: dict
    node_exist: set[str]


def get_hg(graph, anomalies, features, metric_order, timestamps):
    indices = {kind.value: {} for kind in NodeType}
    centers = defaultdict(lambda: defaultdict(list))
    matrices = {kind: [] for kind in indices}
    for node, attrs in graph.nodes(data=True):
        kind, center = attrs["type"], attrs["center"]
        indices[kind][node] = len(indices[kind])
        centers[center][kind].append(node)
        samples = features[kind][node].reindex(columns=metric_order[kind], fill_value=0)
        matrices[kind].append(samples.to_numpy(dtype=np.float32))
    edges = {relation: ([], []) for relation in RELATIONS.values()}
    for source, target in graph.edges:
        source_type = graph.nodes[source]["type"]
        target_type = graph.nodes[target]["type"]
        left, right = edges[RELATIONS[source_type, target_type]]
        left.append(indices[source_type][source])
        right.append(indices[target_type][target])
    hg = heterograph({key: tuple(torch.tensor(ids, dtype=torch.int64) for ids in pair)
                      for key, pair in edges.items() if pair[0]},
                     num_nodes_dict={kind: len(nodes) for kind, nodes in indices.items()})
    for kind, data in matrices.items():
        hg.nodes[kind].data["feat"] = (torch.from_numpy(np.stack(data)) if data else
                                       torch.zeros((0, len(timestamps), len(metric_order[kind]))))
    anomaly_names = {}
    for node in sorted(anomalies.keys() & graph.nodes):
        members = defaultdict(list)
        kind = graph.nodes[node]["type"]
        members[kind].append(f"{graph.nodes[node]['center']}${kind}${node}")
        adjacent = dict.fromkeys((*graph.predecessors(node), *graph.successors(node)))
        for other in adjacent:
            attrs = graph.nodes[other]
            members[attrs["type"]].append(f"neighbor${attrs['center']}${attrs['type']}${other}")
        anomaly_names[node] = dict(members)
    return HeteroWithGraphIndex(hg, GraphIndex(indices), dict(centers), anomaly_names,
                                anomalies, set(graph.nodes))
