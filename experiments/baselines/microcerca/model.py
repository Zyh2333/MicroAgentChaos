# Adapted from WDCloudEdge/MicroCERCA_release (Apache-2.0).
from time import perf_counter

import torch
import torch.nn as nn
import torch.optim as optim
from .graph import HeteroWithGraphIndex, NodeType
from typing import Dict
from .model_aggregate import AggrUnsupervisedGNN
from .config import DELTA, MAX_EPOCHS, MIN_EPOCH, PATIENCE, RnnType
from torch.nn import init
from torch.optim.lr_scheduler import StepLR


class EarlyStopping:
    def __init__(self, patience_output=5, patience=5, delta=1e-6, max_loss=5, min_epoch=500):
        self.patience = patience
        self.patience_output = patience_output
        self.delta = delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False
        self.output_list = []
        self.max_loss = max_loss
        self.min_epoch = min_epoch

    def __call__(self, val_loss, output, epoch):
        if val_loss > self.max_loss or epoch < self.min_epoch:
            self.counter = 0
            self.output_list.clear()
        elif self.best_loss == float('inf'):
            self.best_loss = val_loss
        elif abs(self.best_loss - val_loss) < self.delta:
            self.counter += 1
            self.output_list.append([scores.detach() for scores in output])
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.counter = 0
            self.output_list.clear()
            if val_loss < self.best_loss:
                self.best_loss = val_loss

    def get_patience_output(self):
        if self.patience_output == 0:
            return []
        else:
            return self.output_list[-self.patience_output:]


# An Unsupervised Graph Neural Network Model Combining Failure Backpropagation and Topology Aggregation
class UnsupervisedGNN(nn.Module):
    def __init__(self, anomaly_index, out_channels, hidden_size, graphs: Dict[str, HeteroWithGraphIndex],
                 rnn: RnnType = RnnType.LSTM):
        super(UnsupervisedGNN, self).__init__()
        graph = graphs[next(iter(graphs))]
        sorted_graphs = [graphs[time_sorted] for time_sorted in sorted(graphs.keys())]
        self.aggr_conv = AggrUnsupervisedGNN(sorted_graphs, anomaly_index, out_channels=out_channels,
                                             hidden_size=hidden_size, rnn=rnn,
                                             svc_feat_num=
                                             graph.hetero_graph.nodes[NodeType.SVC.value].data['feat'].shape[2],
                                             node_feat_num=
                                             graph.hetero_graph.nodes[NodeType.NODE.value].data['feat'].shape[2],
                                             instance_feat_num=
                                             graph.hetero_graph.nodes[NodeType.POD.value].data['feat'].shape[2])

    def forward(self, graphs: Dict[str, HeteroWithGraphIndex]):
        aggr_feat, aggr_center_index, aggr_anomaly_index, window_graphs_index, window_time_series_sizes, window_anomaly_time_series = self.aggr_conv(
            graphs)
        return aggr_feat, aggr_center_index, aggr_anomaly_index, window_graphs_index, window_time_series_sizes, window_anomaly_time_series

    def loss(self, aggr_feat, aggr_center_index, aggr_anomaly_index, window_graphs_index, window_time_series_sizes,
             window_anomaly_time_series):
        return self.aggr_conv.loss(aggr_feat, aggr_center_index, aggr_anomaly_index, window_graphs_index,
                                   window_time_series_sizes, window_anomaly_time_series)

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    init.constant_(m.bias, 0)


def train(graphs, anomaly_index, report):
    """Fit the upstream unsupervised GNN on just this sample's telemetry."""
    started = perf_counter()
    model = UnsupervisedGNN(anomaly_index, out_channels=1, hidden_size=64, graphs=graphs)
    model.initialize_weights()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    scheduler = StepLR(optimizer, step_size=200, gamma=0.5)
    early_stopping = EarlyStopping(patience_output=4, patience=PATIENCE, delta=DELTA,
                                  min_epoch=MIN_EPOCH)
    settings = {"model": "HeteroGraphConv + LSTM + center attention", "hidden_size": 64,
                "optimizer": "Adam", "learning_rate": optimizer.param_groups[0]["lr"],
                "loss": "sum of MSE over detected anomalies and their learned neighbor weights",
                "max_epochs": MAX_EPOCHS, "min_epoch": MIN_EPOCH, "patience": PATIENCE,
                "min_delta": DELTA, "scheduler": {"step_size": scheduler.step_size, "gamma": scheduler.gamma},
                "graphs": len(graphs), "graph_anomaly_counts": {
                    window: len(graph.anomaly_name) for window, graph in graphs.items()}}
    report("training_start", settings,
           f"GNN training started with {len(graphs)} topology graph(s), Adam lr={settings['learning_rate']}, "
           f"max_epochs={MAX_EPOCHS}, patience={PATIENCE}")
    epochs = 0
    stop_reason = "max_epochs"
    last_loss = None
    for epoch in range(MAX_EPOCHS):
        optimizer.zero_grad()
        features, *indices = model(graphs)
        loss = model.loss(features, *indices)
        if loss == 0:
            stop_reason = "zero_loss"
            last_loss = 0.0
            break
        if not torch.isfinite(loss):
            raise ValueError("MicroCERCA training loss is not finite")
        last_loss = loss.item()
        early_stopping(last_loss, features, epoch)
        learning_rate = optimizer.param_groups[0]["lr"]
        loss.backward()
        optimizer.step()
        scheduler.step()
        epochs += 1
        if epochs == 1 or epochs % 10 == 0:
            report("training_progress", {"epoch": epochs, "loss": last_loss, "learning_rate": learning_rate},
                   f"epoch {epochs}/{MAX_EPOCHS} loss={last_loss:.8g} lr={learning_rate:.8g}")
        if early_stopping.early_stop:
            stop_reason = "early_stopping"
            break

    scores = {}
    retained_outputs = early_stopping.get_patience_output()
    elapsed = perf_counter() - started
    training = {"epochs": epochs, "stop_reason": stop_reason, "last_loss": last_loss, "training_seconds": elapsed,
                "retained_training_outputs": len(retained_outputs)}
    report("training_end", training,
           f"GNN training ended after {epochs} epoch(s) in {elapsed:.2f}s, "
           f"reason={stop_reason}, last_loss={last_loss:.8g}")
    with torch.no_grad():
        model.eval()
        features, _, _, graph_indices, _, _ = model(graphs)
        for outputs in [*retained_outputs, features]:
            for output, index in zip(outputs, graph_indices):
                values = output.amax(dim=1).tolist()
                for node, i in index.items():
                    scores[node] = scores.get(node, 0.0) + values[i]
    return sorted(scores.items(), key=lambda item: (-item[1], item[0])), training
