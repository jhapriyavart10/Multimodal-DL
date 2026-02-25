import torch
import torch.nn as nn

class MetadataModel(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=64, output_dim=32):
        """
        Simple MLP for processing metadata features.
        
        Args:
            input_dim (int): Number of input features (default: 2 for Age, Sex).
            hidden_dim (int): Size of hidden layers.
            output_dim (int): Size of output embedding.
        """
        super(MetadataModel, self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU()
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Metadata features of shape (Batch, input_dim)
            
        Returns:
            torch.Tensor: Feature embedding of shape (Batch, output_dim)
        """
        return self.net(x)
