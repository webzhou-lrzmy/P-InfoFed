"""Configuration for P-InfoFed framework."""
import argparse
import math
from dataclasses import dataclass


@dataclass
class Config:
    """Configuration dataclass for P-InfoFed."""
    dataset: str = "cifar100"
    num_edges: int = 10
    num_clients_per_edge: int = 10
    selection_ratio: float = 0.3
    num_rounds: int = 200
    local_steps: int = 5          # tau_1
    batch_size: int = 32
    learning_rate: float = 0.001  # local LR eta
    server_lr: float = 1.0        # effective server LR gamma_t/alpha_t
    alpha_edge: float = 0.5       # Dirichlet edge-level
    alpha_client: float = 0.5     # Dirichlet client-level
    epsilon: float = 1e-5         # log-det regularization
    nu: float = 1e-8              # numerical stability
    varsigma: float = 1e-6        # weight normalization threshold
    varsigma_c: float = 1e-6      # cloud weight threshold
    lambda_ref: float = 1.0       # reference decay
    lambda_tem: float = 0.5       # temporal regularization strength
    beta: float = 0.9             # memory EMA decay
    probe_batch_size: int = 8
    seed: int = 42
    device: str = "cuda"
    num_workers: int = 2
    dropout_rate: float = 0.0
    cloud_weighting: str = "adaptive"  # "adaptive" or "fixed"

    @property
    def num_selected(self):
        return max(1, int(self.selection_ratio * self.num_clients_per_edge))

    @property
    def chi_t(self):
        return math.exp(-self.lambda_ref)


def get_config():
    """Parse command-line arguments and return Config."""
    parser = argparse.ArgumentParser(description="P-InfoFed")
    parser.add_argument("--dataset", type=str, default="cifar100",
                        choices=["mnist", "fashionmnist", "cifar10", "cifar100", "femnist"])
    parser.add_argument("--num_edges", type=int, default=10)
    parser.add_argument("--num_clients_per_edge", type=int, default=10)
    parser.add_argument("--selection_ratio", type=float, default=0.3)
    parser.add_argument("--num_rounds", type=int, default=200)
    parser.add_argument("--local_steps", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--alpha_edge", type=float, default=0.5)
    parser.add_argument("--alpha_client", type=float, default=0.5)
    parser.add_argument("--lambda_tem", type=float, default=0.5)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--lambda_ref", type=float, default=1.0)
    parser.add_argument("--dropout_rate", type=float, default=0.0)
    parser.add_argument("--cloud_weighting", type=str, default="adaptive",
                        choices=["adaptive", "fixed"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    config = Config()
    for key, val in vars(args).items():
        if val is not None:
            setattr(config, key, val)

    # Dataset-specific defaults
    if config.dataset in ["mnist", "fashionmnist"]:
        config.learning_rate = 0.01
        config.num_rounds = 200
    elif config.dataset in ["cifar10", "cifar100"]:
        config.learning_rate = 0.001
        config.num_rounds = 500
    elif config.dataset == "femnist":
        config.learning_rate = 0.01
        config.num_rounds = 300
    return config
