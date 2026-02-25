import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveFusion(nn.Module):
    def __init__(self, ecg_dim, meta_dim, num_classes, hidden_dim=128):
        """
        Adaptive Multimodal Fusion using Attention.
        
        Args:
            ecg_dim (int): Dimension of ECG feature embedding.
            meta_dim (int): Dimension of Metadata feature embedding.
            num_classes (int): Number of output classes.
            hidden_dim (int): Common dimension for projection and fusion.
        """
        super(AdaptiveFusion, self).__init__()
        
        # Project both modalities to a common hidden dimension
        self.project_ecg = nn.Sequential(
            nn.Linear(ecg_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim)
        )
        
        self.project_meta = nn.Sequential(
            nn.Linear(meta_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim)
        )
        
        # Attention Mechanism
        # Learn a weight for each modality based on their concatenated features
        self.attention_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2), # Output 2 weights (one for each modality)
            nn.Softmax(dim=1)
        )
        
        # Final Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_classes)
            # No Sigmoid/Softmax here, use BCEWithLogitsLoss or CrossEntropyLoss later
        )

    def forward(self, ecg_features, meta_features):
        """
        Args:
            ecg_features (torch.Tensor): (Batch, ecg_dim)
            meta_features (torch.Tensor): (Batch, meta_dim)
            
        Returns:
            torch.Tensor: Logits (Batch, num_classes)
            torch.Tensor: Attention weights (Batch, 2) - [ecg_weight, meta_weight]
        """
        # 1. Project to common space
        h_ecg = self.project_ecg(ecg_features)   # (Batch, hidden_dim)
        h_meta = self.project_meta(meta_features) # (Batch, hidden_dim)
        
        # 2. Calculate Attention Weights
        # Concatenate projected features
        combined = torch.cat([h_ecg, h_meta], dim=1) # (Batch, hidden_dim * 2)
        
        # Get weights
        attn_weights = self.attention_net(combined) # (Batch, 2)
        
        # Split weights
        w_ecg = attn_weights[:, 0].unsqueeze(1)  # (Batch, 1)
        w_meta = attn_weights[:, 1].unsqueeze(1) # (Batch, 1)
        
        # 3. Fuse embeddings using learned weights
        # Weighted sum: w_ecg * h_ecg + w_meta * h_meta
        fused_embedding = (w_ecg * h_ecg) + (w_meta * h_meta)
        
        # 4. Classification
        logits = self.classifier(fused_embedding)
        
        return logits, attn_weights
