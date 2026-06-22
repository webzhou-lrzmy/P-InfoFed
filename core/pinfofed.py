"""P-InfoFed: Principled Information-driven Federated Learning for HFL.

Main algorithm (Algorithm 1) orchestrating cloud, edge servers, and clients.
"""
import copy
import math
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from ..core.client import Client
from ..core.edge_server import EdgeServer
from ..core.cloud_server import CloudServer
from ..data.partitioner import two_level_dirichlet_partition, get_dataloaders


class PInfoFed:
    """P-InfoFed framework orchestrator.

    Implements Algorithm 1 from the paper:
      1. Cloud broadcasts global model + reference direction
      2. Each edge: probe -> standardize -> reference alignment -> temporal reg -> greedy select
      3. Selected clients: local training -> upload delta_w
      4. Edge: information-driven aggregation
      5. Cloud: adaptive aggregation -> model update
      6. Memory update for responded clients
    """

    def __init__(self, config, model_class, num_classes, dataset, test_loader):
        """
        Args:
            config: Config object.
            model_class: class to instantiate the model.
            num_classes: number of output classes.
            dataset: training dataset (torch Dataset).
            test_loader: DataLoader for test set.
        """
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.num_classes = num_classes
        self.test_loader = test_loader

        # Set random seeds
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        # Create global model
        self.model_class = model_class
        self.global_model = model_class(num_classes=num_classes).to(self.device)

        # Partition data
        self.client_datasets, self.edge_sample_counts, self.client_sample_counts = \
            two_level_dirichlet_partition(
                dataset, config.num_edges, config.num_clients_per_edge,
                config.alpha_edge, config.alpha_client, config.seed
            )
        self.client_loaders = get_dataloaders(
            self.client_datasets, config.batch_size, config.num_workers
        )

        # Initialize edge servers
        self.edge_servers = {}
        for l in range(config.num_edges):
            self.edge_servers[l] = EdgeServer(l, config, self.device)

        # Initialize clients and assign to edge servers
        self.all_clients = {}
        for l in range(config.num_edges):
            for i in range(config.num_clients_per_edge):
                cid = (l, i)
                client_model = model_class(num_classes=num_classes).to(self.device)
                loader = self.client_loaders.get(cid, None)
                n_samples = self.client_sample_counts.get(cid, 0)
                client = Client(cid, client_model, loader, self.device, n_samples)
                self.all_clients[cid] = client
                self.edge_servers[l].add_client(cid, client)

        # Initialize cloud server
        self.cloud = CloudServer(self.global_model, config, self.device)

        # Participation tracking for fairness
        self.participation_history = {cid: 0 for cid in self.all_clients}

        # Results tracking
        self.history = {
            'round': [], 'test_acc': [], 'test_loss': [],
        }

    def _broadcast_model(self):
        """Broadcast global model weights to all clients."""
        global_state = self.cloud.get_model_weights()
        for client in self.all_clients.values():
            client.set_model_weights(global_state)

    def _get_reference_direction(self):
        """Get reference direction for current round (Section 3.1.1, Eq. 4).

        g_ref^t = g^{t-1} (previous global update direction).
        For the probe gradient space, we extract the last-layer gradient.
        """
        if self.cloud.global_direction is None:
            return None

        # The global_direction is a state_dict of delta_w.
        # We need to project it to the last-layer gradient space.
        # We do this by computing the last-layer gradient of the loss
        # w.r.t. the global model, using the direction as a pseudo-gradient.
        # Simpler approach: extract the last-layer weight from delta_w directly.
        model = self.global_model
        if hasattr(model, 'fc1'):
            # CNN: last layer is fc1 (first FC layer)
            layer = model.fc1
        elif hasattr(model, 'fc'):
            # ResNet: last layer is fc
            layer = model.fc
        else:
            return None

        ref = self.cloud.global_direction
        weight_key = None
        bias_key = None
        for name, _ in model.named_parameters():
            if name.endswith('fc1.weight') or name.endswith('fc.weight'):
                weight_key = name
            if name.endswith('fc1.bias') or name.endswith('fc.bias'):
                bias_key = name

        if weight_key and weight_key in ref:
            w = ref[weight_key].flatten()
            if bias_key and bias_key in ref:
                b = ref[bias_key].flatten()
                return torch.cat([w, b])
            return w
        return None

    def _evaluate(self):
        """Evaluate global model on test set."""
        self.global_model.eval()
        correct = 0
        total = 0
        loss_sum = 0.0
        criterion = nn.CrossEntropyLoss()
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.global_model(data)
                loss = criterion(output, target)
                loss_sum += loss.item() * data.size(0)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()

        acc = 100.0 * correct / total
        avg_loss = loss_sum / total
        return acc, avg_loss

    def _apply_dropout(self, selected_ids, dropout_rate):
        """Simulate client dropout after selection (Section 4.5.3)."""
        if dropout_rate <= 0:
            return selected_ids
        rng = np.random.default_rng()
        responded = []
        for cid in selected_ids:
            if rng.random() > dropout_rate:
                responded.append(cid)
        return responded

    def run(self, eval_interval=10):
        """Run P-InfoFed for T rounds (Algorithm 1).

        Args:
            eval_interval: evaluate test accuracy every N rounds.

        Returns:
            history: dict with training history.
        """
        config = self.config

        # Initialize: m_i^{-1} = 0, g^{-1} = 0
        # (already done in constructors)

        for t in tqdm(range(config.num_rounds), desc="P-InfoFed Training"):
            # --- Step 1: Broadcast global model ---
            self._broadcast_model()

            # --- Step 2: Get reference direction ---
            ref_grad = self._get_reference_direction()

            # --- Step 3: Each edge server runs selection ---
            edge_results = {}
            for l in range(config.num_edges):
                edge = self.edge_servers[l]
                available_ids = [cid for cid in edge.clients
                                 if edge.clients[cid].train_loader is not None
                                 and len(edge.clients[cid].train_loader.dataset) > 0]

                result = edge.run_round(available_ids, ref_grad, t)
                if result is not None:
                    edge_results[l] = result

            # --- Step 4: Selected clients perform local training ---
            edge_updates = {}
            edge_info_volumes = {}

            for l, result in edge_results.items():
                selected = result['selected']
                weights = result['weights']
                probes = result['probes']

                # Apply dropout
                responded = self._apply_dropout(selected, config.dropout_rate)

                if len(responded) == 0:
                    continue

                # Clients train locally
                client_deltas = {}
                for cid in responded:
                    client = self.all_clients[cid]
                    # Reload global weights (already done in broadcast)
                    delta_w = client.local_train(config.local_steps, config.learning_rate)
                    if delta_w is not None:
                        client_deltas[cid] = delta_w
                        self.participation_history[cid] += 1

                if len(client_deltas) == 0:
                    continue

                # Renormalize weights over responded set
                total_w = sum(weights[cid] for cid in client_deltas if cid in weights)
                if total_w < config.varsigma:
                    r_bar = {cid: 1.0 / len(client_deltas) for cid in client_deltas}
                else:
                    r_bar = {cid: weights[cid] / total_w for cid in client_deltas
                             if cid in weights}

                # --- Step 5: Information-driven edge aggregation (Eq. 18) ---
                edge_delta = None
                for cid, dw in client_deltas.items():
                    w = r_bar.get(cid, 1.0 / len(client_deltas))
                    if edge_delta is None:
                        edge_delta = {k: w * v.clone() for k, v in dw.items()}
                    else:
                        for k in edge_delta:
                            edge_delta[k] += w * dw[k]

                edge_updates[l] = edge_delta

                # A_l = sum of deltas for responded clients
                # (using planned selection quality per paper's design)
                edge_info_volumes[l] = result['A_l']

                # --- Step 6: Update memory for responded clients (Eq. 9) ---
                self.edge_servers[l].update_memory(
                    [cid for cid in client_deltas], probes
                )

            # --- Step 7: Cloud aggregation (Eq. 20-22) ---
            if len(edge_updates) > 0:
                # Build edge_sample_counts dict for fixed weighting
                esc_dict = {l: self.edge_sample_counts[l] for l in edge_updates}

                global_delta_w = self.cloud.aggregate_edge_updates(
                    edge_updates, edge_info_volumes, esc_dict, t
                )

                # Update global model
                self.cloud.update_global_model(global_delta_w, config.server_lr)

                # Store global direction for next round
                self.cloud.compute_global_direction(global_delta_w)

            # --- Evaluation ---
            if (t + 1) % eval_interval == 0 or t == 0 or t == config.num_rounds - 1:
                acc, loss = self._evaluate()
                self.history['round'].append(t + 1)
                self.history['test_acc'].append(acc)
                self.history['test_loss'].append(loss)
                print(f"  Round {t+1}/{config.num_rounds} - Test Acc: {acc:.2f}% - Loss: {loss:.4f}")

        return self.history

    def compute_fairness_metrics(self):
        """Compute Jain fairness index on participation frequencies (Section 3.7.4)."""
        T = self.config.num_rounds
        freqs = []
        for l in range(self.config.num_edges):
            edge_freqs = []
            for i in range(self.config.num_clients_per_edge):
                cid = (l, i)
                f = self.participation_history.get(cid, 0) / max(T, 1)
                edge_freqs.append(f)
            freqs.extend(edge_freqs)

        freqs = np.array(freqs)
        if freqs.sum() == 0:
            return 0.0, freqs

        # Jain index
        jain = (freqs.sum() ** 2) / (len(freqs) * (freqs ** 2).sum())
        return jain, freqs
