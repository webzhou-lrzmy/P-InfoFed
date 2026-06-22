"""Edge server in the HFL system (Sections 3.2–3.5)."""
import copy
import math
import numpy as np
import torch


class EdgeServer:
    """Edge server performing information-theoretic client selection and aggregation.

    Implements:
      - Last-layer gradient representation (Section 3.2.1)
      - Edge-level gradient standardization (Section 3.2.2)
      - Reference global direction & staleness handling (Section 3.2.3)
      - Log-determinant information surrogate (Section 3.2.4)
      - Temporal stability regularization (Section 3.3)
      - Submodular greedy selection (Section 3.4)
      - Information-driven coupled aggregation (Section 3.5)
    """

    def __init__(self, edge_id, config, device):
        self.edge_id = edge_id
        self.config = config
        self.device = device
        self.clients = {}       # client_id -> Client
        self.memory = {}        # client_id -> tensor (raw sketch space)
        self.probe_dim = None   # dimension of probe gradient

    def add_client(self, client_id, client):
        self.clients[client_id] = client
        self.memory[client_id] = None  # initialized to None; set to zero on first use

    # ------------------------------------------------------------------ #
    #  Section 3.2.1: Last-layer Gradient Representation                #
    # ------------------------------------------------------------------ #
    def collect_probe_gradients(self, available_client_ids):
        """Collect probing gradients from all available clients."""
        probes = {}
        for cid in available_client_ids:
            client = self.clients[cid]
            grad = client.compute_probe_gradient(self.config.probe_batch_size)
            if grad is not None:
                probes[cid] = grad.to(self.device)
                if self.probe_dim is None:
                    self.probe_dim = grad.shape[0]
        return probes

    # ------------------------------------------------------------------ #
    #  Section 3.2.2: Edge-level Gradient Standardization               #
    # ------------------------------------------------------------------ #
    def standardize_gradients(self, probes):
        """Standardize and normalize probe gradients (Section 3.2.2).

        Returns:
            z: dict client_id -> normalized gradient.
            mu: mean vector.
            sigma: scalar dispersion.
        """
        if len(probes) == 0:
            return {}, None, None

        # Stack all probes
        all_grads = torch.stack(list(probes.values()))  # (N, d)
        mu = all_grads.mean(dim=0)                       # (d,)
        diff = all_grads - mu.unsqueeze(0)               # (N, d)
        sigma = torch.sqrt((diff ** 2).sum() / len(probes))  # scalar

        nu = self.config.nu
        z = {}
        for cid, grad in probes.items():
            z_hat = (grad - mu) / (sigma + nu)
            z_norm = torch.norm(z_hat, p=2)
            z[cid] = z_hat / (z_norm + nu)

        return z, mu, sigma

    def standardize_reference(self, ref_grad, mu, sigma):
        """Standardize the reference direction using edge-level statistics."""
        nu = self.config.nu
        if ref_grad is None:
            return None
        z_hat = (ref_grad.to(self.device) - mu) / (sigma + nu)
        z_norm = torch.norm(z_hat, p=2)
        z_ref = z_hat / (z_norm + nu)
        return z_ref

    # ------------------------------------------------------------------ #
    #  Section 3.2.3: Reference Global Direction & Staleness             #
    # ------------------------------------------------------------------ #
    def compute_reference_scores(self, z, z_ref, t):
        """Compute reference relevance scores q_i (Eq. 7)."""
        chi = self.config.chi_t
        q = {}
        for cid, z_i in z.items():
            if t == 0 or z_ref is None:
                q[cid] = 1.0
            else:
                alignment = torch.dot(z_i, z_ref).item()
                alignment = max(alignment, 0.0)  # [x]_+
                q[cid] = (1.0 - chi) + chi * alignment
        return q

    # ------------------------------------------------------------------ #
    #  Section 3.3: Temporal Stability Regularization                    #
    # ------------------------------------------------------------------ #
    def compute_temporal_scores(self, z, mu, sigma, t):
        """Compute temporal consistency scores c_i (Section 3.3.2)."""
        nu = self.config.nu
        c = {}
        for cid, z_i in z.items():
            mem = self.memory.get(cid, None)
            if mem is None or t == 0:
                c[cid] = 0.0
                continue
            # Standardize memory using current pool statistics (Eq. 11)
            m_hat = (mem.to(self.device) - mu) / (sigma + nu)
            m_bar = m_hat / (torch.norm(m_hat, p=2) + nu)
            # Temporal consistency score (Eq. 12)
            score = torch.dot(z_i, m_bar).item()
            c[cid] = max(score, 0.0)
        return c

    def compute_regularized_weights(self, q, c):
        """Compute regularized weights omega_i (Eq. 13)."""
        omega = {}
        lam = self.config.lambda_tem
        for cid in q:
            omega[cid] = q[cid] * (1.0 + lam * c[cid])
        return omega

    # ------------------------------------------------------------------ #
    #  Section 3.4: Submodular Greedy Selection                          #
    # ------------------------------------------------------------------ #
    def greedy_select(self, z, omega, budget):
        """Greedy submodular maximization of log-det objective (Section 3.4).

        Implements Sherman-Morrison updates for efficient marginal gain computation.

        Returns:
            selected: list of client_ids.
            deltas: dict client_id -> marginal gain delta_i.
        """
        eps = self.config.epsilon
        candidates = list(z.keys())
        K = min(budget, len(candidates))

        if K == 0:
            return [], {}

        d = self.probe_dim
        device = self.device

        # Precompute z vectors as matrix (N, d)
        z_list = [z[cid] for cid in candidates]
        Z = torch.stack(z_list)  # (N, d)
        w_list = torch.tensor([omega[cid] for cid in candidates],
                              dtype=torch.float64, device=device)
        Z = Z.double()

        # P = M^{-1} = I initially (M = I + (1/eps) * sum omega_i z_i z_i^T)
        P = torch.eye(d, dtype=torch.float64, device=device)

        selected_mask = torch.zeros(len(candidates), dtype=torch.bool, device=device)
        selected = []
        deltas = {}

        for k in range(K):
            # Compute marginal gain for all unselected candidates
            # Delta_i = log(1 + (omega_i/eps) * z_i^T P z_i)
            # z_i^T P z_i for all i
            ZP = Z @ P                      # (N, d)
            quad = torch.sum(ZP * Z, dim=1)  # (N,) = z_i^T P z_i
            gains = torch.log(1.0 + (w_list.double() / eps) * quad)

            # Mask already selected
            gains[selected_mask] = -float('inf')

            # Select best
            best_idx = torch.argmax(gains).item()
            best_cid = candidates[best_idx]
            best_gain = gains[best_idx].item()

            selected_mask[best_idx] = True
            selected.append(best_cid)
            deltas[best_cid] = best_gain

            # Sherman-Morrison update: P_k = P_{k-1} - alpha * P z z^T P / (1 + alpha * z^T P z)
            alpha_k = w_list[best_idx].item() / eps
            z_k = Z[best_idx]               # (d,)
            Pz = P @ z_k                     # (d,)
            quad_k = torch.dot(z_k, Pz).item()
            denom = 1.0 + alpha_k * quad_k
            P = P - (alpha_k / denom) * torch.outer(Pz, Pz)

        return selected, deltas

    # ------------------------------------------------------------------ #
    #  Section 3.4: Aggregation Weights from Marginal Gains              #
    # ------------------------------------------------------------------ #
    def compute_aggregation_weights(self, selected, deltas):
        """Normalize marginal gains into aggregation weights (Eq. 15)."""
        if len(selected) == 0:
            return {}

        total = sum(deltas[cid] for cid in selected)
        varsigma = self.config.varsigma

        if total < varsigma:
            w = 1.0 / len(selected)
            return {cid: w for cid in selected}

        weights = {cid: deltas[cid] / total for cid in selected}
        return weights

    # ------------------------------------------------------------------ #
    #  Section 3.3.1: Memory Update                                       #
    # ------------------------------------------------------------------ #
    def update_memory(self, responded_client_ids, probes):
        """Update historical sketch memory for responded clients (Eq. 9)."""
        beta = self.config.beta
        for cid in responded_client_ids:
            if cid in probes:
                if self.memory.get(cid) is None:
                    self.memory[cid] = probes[cid].cpu().clone()
                else:
                    self.memory[cid] = (beta * self.memory[cid].cpu() +
                                        (1 - beta) * probes[cid].cpu())

    # ------------------------------------------------------------------ #
    #  Full edge-level pipeline for one round                            #
    # ------------------------------------------------------------------ #
    def run_round(self, available_client_ids, ref_grad, t):
        """Execute one complete edge-level round.

        Steps:
          1. Collect probe gradients (Section 3.2.1)
          2. Standardize gradients (Section 3.2.2)
          3. Compute reference scores (Section 3.2.3)
          4. Compute temporal scores (Section 3.3)
          5. Compute regularized weights (Section 3.3.3)
          6. Greedy submodular selection (Section 3.4)
          7. Compute aggregation weights (Section 3.4)
          8. Return selected clients and weights

        Returns:
            result: dict with keys:
                'probes': raw probe gradients
                'z': standardized gradients
                'selected': list of selected client_ids
                'deltas': dict of marginal gains
                'weights': dict of aggregation weights
                'A_l': total information volume F_l(S)
        """
        # Step 1: Collect probes
        probes = self.collect_probe_gradients(available_client_ids)
        if len(probes) == 0:
            return None

        # Step 2: Standardize
        z, mu, sigma = self.standardize_gradients(probes)

        # Standardize reference
        z_ref = None
        if ref_grad is not None and t > 0:
            z_ref = self.standardize_reference(ref_grad, mu, sigma)

        # Step 3: Reference relevance scores
        q = self.compute_reference_scores(z, z_ref, t)

        # Step 4: Temporal consistency scores
        c = self.compute_temporal_scores(z, mu, sigma, t)

        # Step 5: Regularized weights
        omega = self.compute_regularized_weights(q, c)

        # Step 6: Greedy selection
        budget = self.config.num_selected
        selected, deltas = self.greedy_select(z, omega, budget)

        # Step 7: Aggregation weights
        weights = self.compute_aggregation_weights(selected, deltas)

        # Step 8: Total information volume A_l = sum of deltas = F_l(S)
        A_l = sum(deltas[cid] for cid in selected)

        return {
            'probes': probes,
            'z': z,
            'selected': selected,
            'deltas': deltas,
            'weights': weights,
            'A_l': A_l,
        }
