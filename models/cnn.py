"""CNN model for MNIST / FashionMNIST / FEMNIST."""
import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """Two-conv-layer CNN as described in the paper (Section 4.1)."""

    def __init__(self, num_classes=10, input_channels=1):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, padding=2)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def get_last_layer_gradient(self):
        """Return gradient of the first FC layer (fc1) — the probing layer."""
        if self.fc1.weight.grad is not None:
            grad = self.fc1.weight.grad.clone().flatten()
            if self.fc1.bias.grad is not None:
                grad = torch.cat([grad, self.fc1.bias.grad.clone().flatten()])
            return grad
        return None
