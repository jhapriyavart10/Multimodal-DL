import torch
import torch.nn as nn
import torch.nn.functional as F

class ECGCNN(nn.Module):
    def __init__(self, input_channels=12, base_filters=64):
        """
        1D CNN for ECG signal feature extraction.
        
        Args:
            input_channels (int): Number of input ECG leads (default: 12).
            base_filters (int): Number of filters in the first layer.
        """
        super(ECGCNN, self).__init__()
        
        # Block 1
        self.conv1 = nn.Conv1d(input_channels, base_filters, kernel_size=15, padding=7, bias=False) # Keep length
        self.bn1 = nn.BatchNorm1d(base_filters)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2) # Downsample by 2
        
        # Block 2
        self.conv2 = nn.Conv1d(base_filters, base_filters * 2, kernel_size=15, padding=7, bias=False)
        self.bn2 = nn.BatchNorm1d(base_filters * 2)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2) # Downsample by 2
        
        # Block 3
        self.conv3 = nn.Conv1d(base_filters * 2, base_filters * 4, kernel_size=7, padding=3, bias=False)
        self.bn3 = nn.BatchNorm1d(base_filters * 4)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2) # Downsample by 2
        
        # Block 4
        self.conv4 = nn.Conv1d(base_filters * 4, base_filters * 8, kernel_size=7, padding=3, bias=False)
        self.bn4 = nn.BatchNorm1d(base_filters * 8)
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2) # Downsample by 2
        
        # Global Average Pooling to get fixed size vector from variable length input
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        
        self.relu = nn.ReLU()

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (Batch, Channels, Time)
            
        Returns:
            torch.Tensor: Feature embedding of shape (Batch, base_filters * 8)
        """
        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool1(x)
        
        # Block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool2(x)
        
        # Block 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.pool3(x)
        
        # Block 4
        x = self.conv4(x)
        x = self.bn4(x)
        x = self.relu(x)
        x = self.pool4(x)
        
        # Global Pooling -> (Batch, Channels, 1)
        x = self.adaptive_pool(x)
        
        # Flatten -> (Batch, Channels)
        x = torch.flatten(x, 1)
        
        return x
