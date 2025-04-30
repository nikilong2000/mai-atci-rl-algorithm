# network.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class QNetwork(nn.Module):
    """CNN Q-Network for Atari environments."""

    def __init__(self, input_shape_hwc, action_dim):  # Accept H, W, C format
        super(QNetwork, self).__init__()
        # Input shape is expected as (height, width, channels), e.g., (210, 160, 3)
        height, width, channels = input_shape_hwc
        self.channels = channels
        self.height = height
        self.width = width
        # Define the correct shape for Conv2d: (channels, height, width)
        input_shape_chw = (channels, height, width)

        # Convolutional layers (following Nature DQN architecture)
        self.conv1 = nn.Conv2d(self.channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        # Calculate flattened size after conv layers dynamically using the CHW shape
        conv_output_size = self._get_conv_output_dim(input_shape_chw)

        # Fully connected layers
        self.fc1 = nn.Linear(conv_output_size, 512)
        self.fc2 = nn.Linear(512, action_dim)

    def _get_conv_output_dim(self, shape_chw):  # Expects (C, H, W) shape
        # Helper function to calculate the output size of conv layers
        # Pass a dummy tensor through the conv layers
        with torch.no_grad():
            # shape_chw is (channels, height, width)
            dummy_input = torch.zeros(1, *shape_chw)  # Batch size of 1, C, H, W
            # Apply convolutions
            conv_out = self.conv1(dummy_input)
            conv_out = F.relu(conv_out)
            conv_out = self.conv2(conv_out)
            conv_out = F.relu(conv_out)
            conv_out = self.conv3(conv_out)
            return int(np.prod(conv_out.size()))  # Product of dimensions

    def forward(self, x):
        # Input x assumed to be normalized (e.g., divided by 255)
        # Shape: (batch_size, height, width, channels)
        # Permute to (batch_size, channels, height, width) for Conv2d
        x = x.permute(0, 3, 1, 2).contiguous()  # Add contiguous() for memory layout

        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # Flatten the output for the fully connected layers
        x = x.view(x.size(0), -1)  # Or x.flatten(start_dim=1)

        x = F.relu(self.fc1(x))
        q_values = self.fc2(x)
        return q_values
