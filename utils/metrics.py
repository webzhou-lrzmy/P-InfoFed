"""Utility metrics for P-InfoFed evaluation."""
import numpy as np
import torch
import torch.nn as nn


def jain_index(values):
    """Compute Jain fairness index.

    J = (sum(f_i))^2 / (N * sum(f_i^2))

    Args:
        values: array-like of participation frequencies.

    Returns:
        Jain index in [1/N, 1].
    """
    values = np.array(values, dtype=np.float64)
    n = len(values)
    if n == 0:
        return 0.0
    s = values.sum()
    s2 = (values ** 2).sum()
    if s2 == 0:
        return 0.0
    return (s ** 2) / (n * s2)


def evaluate_model(model, test_loader, device):
    """Evaluate model accuracy and loss on test set.

    Args:
        model: torch model.
        test_loader: DataLoader for test set.
        device: torch device.

    Returns:
        accuracy (%), average loss.
    """
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            loss_sum += loss.item() * data.size(0)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    acc = 100.0 * correct / total
    avg_loss = loss_sum / total
    return acc, avg_loss


def compute_client_accuracy_variance(model_class, num_classes, global_state,
                                      client_loaders, device):
    """Compute accuracy variance across clients.

    Args:
        model_class: model class.
        num_classes: number of classes.
        global_state: state_dict of global model.
        client_loaders: dict of client DataLoaders.
        device: torch device.

    Returns:
        variance of client accuracies, worst-client accuracy.
    """
    model = model_class(num_classes=num_classes).to(device)
    model.load_state_dict(global_state)
    model.eval()

    accs = []
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for cid, loader in client_loaders.items():
            if loader is None or len(loader.dataset) == 0:
                continue
            correct = 0
            total = 0
            for data, target in loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
            acc = 100.0 * correct / total
            accs.append(acc)

    accs = np.array(accs)
    return float(np.var(accs)), float(np.min(accs))
