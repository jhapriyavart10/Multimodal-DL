import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from captum.attr import IntegratedGradients
from captum.attr import visualization as viz

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.ecg_model import ECGCNN
from models.metadata_model import MetadataModel
from fusion.adaptive_fusion import AdaptiveFusion

class ECGExplainer:
    def __init__(self, ecg_model, meta_model, fusion_model, device):
        self.ecg_model = ecg_model.to(device).eval()
        self.meta_model = meta_model.to(device).eval()
        self.fusion_model = fusion_model.to(device).eval()
        self.device = device
        
        # Wrapped model for Captum
        # Captum expects a single forward function. 
        # We need to wrap our individual models into one end-to-end callable.
        self.full_model = self._create_full_model()

    def _create_full_model(self):
        class FullModelWrapper(torch.nn.Module):
            def __init__(self, ecg, meta, fusion):
                super().__init__()
                self.ecg = ecg
                self.meta = meta
                self.fusion = fusion
            
            def forward(self, ecg_input, meta_input):
                ecg_emb = self.ecg(ecg_input)
                meta_emb = self.meta(meta_input)
                logits, _ = self.fusion(ecg_emb, meta_emb)
                return logits

        return FullModelWrapper(self.ecg_model, self.meta_model, self.fusion_model).to(self.device)

    def explain_instance(self, ecg_tensor, meta_tensor, target_class_idx):
        """
        Explain a single instance using Integrated Gradients.
        
        Args:
            ecg_tensor: (1, Channels, Time)
            meta_tensor: (1, Features)
            target_class_idx: int index of the class to explain
        """
        ig = IntegratedGradients(self.full_model)
        
        # Baselines (zeros)
        ecg_baseline = torch.zeros_like(ecg_tensor)
        meta_baseline = torch.zeros_like(meta_tensor)
        
        # Compute attributions
        # We pass both inputs as a tuple
        attributions, delta = ig.attribute(
            inputs=(ecg_tensor, meta_tensor),
            baselines=(ecg_baseline, meta_baseline),
            target=target_class_idx,
            n_steps=50,
            return_convergence_delta=True
        )
        
        ecg_attr, meta_attr = attributions
        
        return ecg_attr, meta_attr, delta

    def visualize_ecg_importance(self, ecg_signal, ecg_attr, channel_idx=0, savedir='explanations'):
        """
        Visualize importance for a specific ECG lead.
        """
        if not os.path.exists(savedir):
            os.makedirs(savedir)
            
        ecg_np = ecg_signal.squeeze().cpu().detach().numpy()
        attr_np = ecg_attr.squeeze().cpu().detach().numpy()
        
        # Plot
        plt.figure(figsize=(15, 5))
        
        # Normalize attributes for visualization
        attr_norm = (attr_np[channel_idx] - attr_np[channel_idx].min()) / \
                    (attr_np[channel_idx].max() - attr_np[channel_idx].min() + 1e-8)
        
        x = np.arange(len(ecg_np[channel_idx]))
        y = ecg_np[channel_idx]
        
        # Plot original signal
        plt.plot(x, y, label='Original Signal', color='black', alpha=0.5)
        
        # Scatter plot colored by importance
        # Green = Positive contribution, Red = Negative
        plt.scatter(x, y, c=attr_np[channel_idx], cmap='RdYlGn', s=10, label='Importance')
        plt.colorbar(label='Feature Importance')
        
        plt.title(f'Integrated Gradients for Lead {channel_idx+1}')
        plt.xlabel('Time Steps')
        plt.ylabel('Amplitude')
        plt.legend()
        
        save_path = os.path.join(savedir, f'ecg_importance_lead_{channel_idx}.png')
        plt.savefig(save_path)
        plt.close()
        print(f"Saved ECG visualization to {save_path}")

    def visualize_metadata_importance(self, meta_values, meta_attr, feature_names=['Age', 'Sex'], savedir='explanations'):
        """
        Visualize importance for metadata features.
        """
        if not os.path.exists(savedir):
            os.makedirs(savedir)
            
        attr_np = meta_attr.squeeze().cpu().detach().numpy()
        values_np = meta_values.squeeze().cpu().detach().numpy()
        
        plt.figure(figsize=(8, 6))
        plt.bar(feature_names, attr_np, color=['green' if x > 0 else 'red' for x in attr_np])
        plt.axhline(0, color='black', linewidth=0.8)
        plt.title('Metadata Feature Importance')
        plt.ylabel('Attribution Score')
        
        for i, v in enumerate(values_np):
            plt.text(i, attr_np[i], f'Val: {v:.2f}', ha='center', va='bottom' if attr_np[i]>0 else 'top')
            
        save_path = os.path.join(savedir, 'metadata_importance.png')
        plt.savefig(save_path)
        plt.close()
        print(f"Saved metadata visualization to {save_path}")

# Example usage block (commented out)
if __name__ == "__main__":
    # Load your models and data here...
    pass
