"""Client in the HFL system (Section 3.1)."""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset


class Client:
    """A single federated learning client.

    Attributes:
        client_id: tuple (edge_idx, client_idx).
        model: local copy of the global model.
        train_loader: DataLoader for this client's data.
        device: torch device.
    """

    def __init__(self, client_id, model, train_loader, device, num_samples):
        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.device = device
        self.num_samples = num_samples
        self.criterion = nn.CrossEntropyLoss()

    def set_model_weights(self, state_dict):
        """Load global model weights into local model."""
        self.model.load_state_dict(state_dict)

    def get_model_weights(self):
        """Return current model state_dict (on CPU)."""
        return {k: v.cpu() for k, v in self.model.state_dict().items()}

    def compute_probe_gradient(self, probe_batch_size=8):
        """Compute last-layer gradient sketch on a probing mini-batch (Section 3.2.1).

        Returns:
            probe_grad: 1D tensor of the last-layer gradient.
        """
        self.model.eval()
        self.model.zero_grad()

        if self.train_loader is None or len(self.train_loader.dataset) == 0:
            return None

        # Sample a small probing batch
        try:
            data, target = next(iter(self.train_loader))
        except StopIteration:
            return None

        # Use at most probe_batch_size samples
        if data.size(0) > probe_batch_size:
            data = data[:probe_batch_size]
            target = target[:probe_batch_size]

        data, target = data.to(self.device), target.to(self.device)
        output = self.model(data)
        loss = self.criterion(output, target)
        loss.backward()

        probe_grad = self.model.get_last_layer_gradient()
        self.model.zero_grad()
        return probe_grad

    def local_train(self, local_steps, lr):
        """Perform tau_1 local SGD steps (Section 3.1.1).

        Args:
            local_steps: number of local SGD steps (tau_1).
            lr: local learning rate (eta).

        Returns:
            delta_w: model update = w_{tau_1} - w_0, as state_dict on CPU.
        """
        if self.train_loader is None or len(self.train_loader.dataset) == 0:
            return None

        self.model.train()
        optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)

        initial_state = {k: v.clone() for k, v in self.model.state_dict().items()}

        step = 0
        while step < local_steps:
            for data, target in self.train_loader:
                if step >= local_steps:
                    break
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                optimizer.step()
                step += 1

        # Compute delta_w = w_{tau_1} - w_0
        final_state = self.model.state_dict()
        delta_w = {}
        for k in final_state:
            delta_w[k] = (final_state[k] - initial_state[k].to(self.device)).cpu()

        return delta_w
