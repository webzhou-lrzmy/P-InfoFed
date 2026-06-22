"""Main entry point for P-InfoFed experiments.

Usage:
    python -m p_infofed.main --dataset cifar100 --num_edges 10 --num_clients_per_edge 10
    python -m p_infofed.main --dataset mnist --selection_ratio 0.3 --num_rounds 200
    python -m p_infofed.main --dataset cifar10 --alpha_edge 0.1 --alpha_client 0.1

The script:
  1. Loads the specified dataset
  2. Partitions data with two-level Dirichlet heterogeneity
  3. Runs P-InfoFed for T rounds
  4. Reports final accuracy, fairness, and convergence metrics
"""
import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from .config import get_config
from .models.cnn import SimpleCNN
from .models.resnet import ResNet18CIFAR
from .core.pinfofed import PInfoFed
from .utils.metrics import jain_index, evaluate_model


def load_dataset(config):
    """Load dataset and return train_dataset, test_loader, model_class, num_classes."""
    data_dir = "./data"
    os.makedirs(data_dir, exist_ok=True)

    dataset_name = config.dataset

    if dataset_name == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = torchvision.datasets.MNIST(
            data_dir, train=True, download=True, transform=transform)
        test_dataset = torchvision.datasets.MNIST(
            data_dir, train=False, download=True, transform=transform)
        model_class = SimpleCNN
        num_classes = 10
        input_channels = 1

    elif dataset_name == "fashionmnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,))
        ])
        train_dataset = torchvision.datasets.FashionMNIST(
            data_dir, train=True, download=True, transform=transform)
        test_dataset = torchvision.datasets.FashionMNIST(
            data_dir, train=False, download=True, transform=transform)
        model_class = SimpleCNN
        num_classes = 10
        input_channels = 1

    elif dataset_name == "cifar10":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
        ])
        train_dataset = torchvision.datasets.CIFAR10(
            data_dir, train=True, download=True, transform=transform_train)
        test_dataset = torchvision.datasets.CIFAR10(
            data_dir, train=False, download=True, transform=transform_test)
        model_class = ResNet18CIFAR
        num_classes = 10

    elif dataset_name == "cifar100":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))
        ])
        train_dataset = torchvision.datasets.CIFAR100(
            data_dir, train=True, download=True, transform=transform_train)
        test_dataset = torchvision.datasets.CIFAR100(
            data_dir, train=False, download=True, transform=transform_test)
        model_class = ResNet18CIFAR
        num_classes = 100

    elif dataset_name == "femnist":
        # FEMNIST requires torchvision EMNIST or custom loader.
        # Here we use EMNIST 'byclass' as a proxy (62 classes).
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        try:
            train_dataset = torchvision.datasets.EMNIST(
                data_dir, split='byclass', train=True, download=True, transform=transform)
            test_dataset = torchvision.datasets.EMNIST(
                data_dir, split='byclass', train=False, download=True, transform=transform)
            num_classes = 62
        except Exception:
            # Fallback to MNIST if EMNIST not available
            print("Warning: EMNIST not available, falling back to MNIST.")
            train_dataset = torchvision.datasets.MNIST(
                data_dir, train=True, download=True, transform=transform)
            test_dataset = torchvision.datasets.MNIST(
                data_dir, train=False, download=True, transform=transform)
            num_classes = 10
        model_class = SimpleCNN

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False,
                             num_workers=config.num_workers)

    return train_dataset, test_loader, model_class, num_classes


def main():
    """Main training and evaluation loop."""
    config = get_config()
    print("=" * 60)
    print("P-InfoFed: Information-theoretic Submodular HFL")
    print("=" * 60)
    print(f"Dataset:           {config.dataset}")
    print(f"Edges:             {config.num_edges}")
    print(f"Clients/edge:      {config.num_clients_per_edge}")
    print(f"Selection ratio:   {config.selection_ratio}")
    print(f"Num selected:      {config.num_selected}")
    print(f"Rounds:            {config.num_rounds}")
    print(f"Local steps:       {config.local_steps}")
    print(f"Learning rate:     {config.learning_rate}")
    print(f"Alpha (edge):      {config.alpha_edge}")
    print(f"Alpha (client):    {config.alpha_client}")
    print(f"Lambda_tem:        {config.lambda_tem}")
    print(f"Beta:              {config.beta}")
    print(f"Lambda_ref:        {config.lambda_ref}")
    print(f"Dropout rate:      {config.dropout_rate}")
    print(f"Cloud weighting:   {config.cloud_weighting}")
    print(f"Device:            {config.device}")
    print("=" * 60)

    # Set device
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    config.device = str(device)
    print(f"Using device: {device}")

    # Load data
    print("\nLoading dataset...")
    train_dataset, test_loader, model_class, num_classes = load_dataset(config)
    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_loader.dataset)}")

    # Initialize P-InfoFed
    print("\nInitializing P-InfoFed...")
    pinfofed = PInfoFed(config, model_class, num_classes, train_dataset, test_loader)

    # Print partition info
    total_clients = config.num_edges * config.num_clients_per_edge
    active_clients = sum(1 for cid in pinfofed.all_clients
                         if pinfofed.all_clients[cid].num_samples > 0)
    print(f"Total clients: {total_clients}, Active: {active_clients}")
    for l in range(config.num_edges):
        edge_total = pinfofed.edge_sample_counts[l]
        print(f"  Edge {l}: {edge_total} samples")

    # Run training
    print("\nStarting training...")
    history = pinfofed.run(eval_interval=max(1, config.num_rounds // 20))

    # Final evaluation
    print("\n" + "=" * 60)
    print("Final Results")
    print("=" * 60)
    final_acc, final_loss = evaluate_model(pinfofed.global_model, test_loader, device)
    print(f"Final Test Accuracy: {final_acc:.2f}%")
    print(f"Final Test Loss:     {final_loss:.4f}")

    # Last 20 rounds average
    last_20 = history['test_acc'][-min(20, len(history['test_acc'])):]
    avg_acc = np.mean(last_20)
    print(f"Avg Accuracy (last 20 evals): {avg_acc:.2f}%")

    # Fairness
    jain, freqs = pinfofed.compute_fairness_metrics()
    print(f"Jain Fairness Index: {jain:.4f}")
    print(f"Participation rate - Mean: {np.mean(freqs):.4f}, Std: {np.std(freqs):.4f}")

    # Save results
    results = {
        'config': {k: v for k, v in vars(config).items() if not k.startswith('_')},
        'final_accuracy': final_acc,
        'avg_accuracy_last20': avg_acc,
        'jain_index': jain,
        'history': history,
    }
    results_path = f"results_{config.dataset}_seed{config.seed}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
