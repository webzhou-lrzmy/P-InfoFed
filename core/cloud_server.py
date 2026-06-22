"""Cloud server in the HFL system (Section 3.5)."""
import copy
import torch


class CloudServer:
    """Cloud server performing global model aggregation.

    Implements:
      - Cloud-level aggregation with adaptive or fixed weights (Section 3.5)
      - Global model update (Eq. 22)
    """

    def __init__(self, model, config, device):
        self.model = model
        self.config = config
        self.device = device
        self.global_direction = None  # g_ref for next round

    def get_model_weights(self):
        return {k: v.cpu() for k, v in self.model.state_dict().items()}

    def set_model_weights(self, state_dict):
        self.model.load_state_dict(state_dict)

    def aggregate_edge_updates(self, edge_updates, edge_info_volumes,
                               edge_sample_counts, t):
        """Aggregate edge-level updates into global update (Section 3.5).

        Args:
            edge_updates: dict edge_id -> delta_w (state_dict of model increments).
            edge_info_volumes: dict edge_id -> A_l (total information volume).
            edge_sample_counts: list of sample counts per edge (for fixed weighting).
            t: current round (0-indexed).

        Returns:
            global_delta_w: aggregated model update (state_dict).
        """
        active_edges = list(edge_updates.keys())
        if len(active_edges) == 0:
            return None

        # Compute cloud weights
        if self.config.cloud_weighting == "adaptive" and t > 0:
            # Adaptive: b_l proportional to A_l (Eq. 20)
            total_A = sum(edge_info_volumes[eid] for eid in active_edges)
            varsigma_c = self.config.varsigma_c
            if total_A < varsigma_c:
                b = {eid: 1.0 / len(active_edges) for eid in active_edges}
            else:
                b = {eid: edge_info_volumes[eid] / total_A for eid in active_edges}
        else:
            # Fixed: proportional to sample size p_l
            total_samples = sum(edge_sample_counts[eid] for eid in active_edges)
            if total_samples == 0:
                b = {eid: 1.0 / len(active_edges) for eid in active_edges}
            else:
                b = {eid: edge_sample_counts[eid] / total_samples for eid in active_edges}

        # Weighted average of edge updates
        global_delta_w = None
        for eid in active_edges:
            dw = edge_updates[eid]
            if global_delta_w is None:
                global_delta_w = {k: b[eid] * v.clone() for k, v in dw.items()}
            else:
                for k in global_delta_w:
                    global_delta_w[k] += b[eid] * dw[k]

        return global_delta_w

    def update_global_model(self, global_delta_w, server_lr):
        """Update global model: w^{t+1} = w^t + gamma_t * delta_w (Eq. 22)."""
        if global_delta_w is None:
            return

        state_dict = self.model.state_dict()
        for k in state_dict:
            state_dict[k] += (server_lr * global_delta_w[k]).to(self.device)
        self.model.load_state_dict(state_dict)

    def compute_global_direction(self, global_delta_w):
        """Store global direction for next round's reference (Eq. 4).

        g_ref^{t+1} = g^t = -delta_w^t / alpha_t
        Since we use the model-increment form, we store delta_w as the reference.
        """
        if global_delta_w is not None:
            self.global_direction = global_delta_w
