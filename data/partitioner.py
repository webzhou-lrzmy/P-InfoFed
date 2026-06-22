"""Data partitioning with two-level Dirichlet heterogeneity (Section 4.1)."""
import numpy as np
import torch
from torch.utils.data import Subset, DataLoader


def dirichlet_partition(labels, num_parts, alpha, rng):
    """Partition data indices into num_parts using Dirichlet distribution.

    Args:
        labels: array of class labels.
        num_parts: number of partitions.
        alpha: Dirichlet concentration parameter.
        rng: numpy random generator.

    Returns:
        List of index arrays, one per partition.
    """
    num_classes = len(np.unique(labels))
    class_indices = [np.where(labels == c)[0] for c in range(num_classes)]
    partitions = [[] for _ in range(num_parts)]

    for c in range(num_classes):
        rng.shuffle(class_indices[c])
        proportions = rng.dirichlet(np.repeat(alpha, num_parts))
        # Ensure at least 1 sample per part if possible
        proportions = proportions / proportions.sum()
        split_points = (np.cumsum(proportions) * len(class_indices[c])).astype(int)
        split_points = np.unique(split_points)
        split_points = np.concatenate([[0], split_points, [len(class_indices[c])]])
        for p in range(min(num_parts, len(split_points) - 1)):
            partitions[p].extend(class_indices[c][split_points[p]:split_points[p + 1]])

    return [np.array(p) for p in partitions]


def two_level_dirichlet_partition(dataset, num_edges, num_clients_per_edge,
                                  alpha_edge, alpha_client, seed=42):
    """Two-level Dirichlet partitioning: edge-level then client-level.

    edge-level: q_l ~ Dir(alpha_edge * 1_C)
    client-level: p_{i|l} ~ Dir(alpha_client * q_l)

    Args:
        dataset: torch Dataset with .targets attribute.
        num_edges: number of edge servers L.
        num_clients_per_edge: number of clients per edge.
        alpha_edge: edge-level Dirichlet concentration.
        alpha_client: client-level Dirichlet concentration.
        seed: random seed.

    Returns:
        client_datasets: dict mapping (edge_idx, client_idx) -> Subset.
        edge_sample_counts: list of total samples per edge.
        client_sample_counts: dict mapping (edge_idx, client_idx) -> int.
    """
    rng = np.random.default_rng(seed)
    labels = np.array(dataset.targets) if hasattr(dataset, 'targets') else \
             np.array([dataset[i][1] for i in range(len(dataset))])
    num_classes = len(np.unique(labels))

    # Level 1: partition dataset among edges
    edge_partitions = dirichlet_partition(labels, num_edges, alpha_edge, rng)

    client_datasets = {}
    edge_sample_counts = []
    client_sample_counts = {}

    for l in range(num_edges):
        edge_indices = edge_partitions[l]
        edge_labels = labels[edge_indices]

        # Level 2: partition edge's data among clients
        if len(edge_indices) > 0:
            client_partitions = dirichlet_partition(
                edge_labels, num_clients_per_edge, alpha_client, rng
            )
        else:
            client_partitions = [np.array([]) for _ in range(num_clients_per_edge)]

        edge_total = 0
        for i in range(num_clients_per_edge):
            client_idx_array = edge_indices[client_partitions[i]]
            client_datasets[(l, i)] = Subset(dataset, client_idx_array)
            client_sample_counts[(l, i)] = len(client_idx_array)
            edge_total += len(client_idx_array)

        edge_sample_counts.append(edge_total)

    return client_datasets, edge_sample_counts, client_sample_counts


def get_dataloaders(client_datasets, batch_size, num_workers=0):
    """Create DataLoaders for each client."""
    loaders = {}
    for key, subset in client_datasets.items():
        if len(subset) > 0:
            loaders[key] = DataLoader(subset, batch_size=min(batch_size, len(subset)),
                                      shuffle=True, num_workers=num_workers,
                                      drop_last=False)
        else:
            loaders[key] = None
    return loaders
