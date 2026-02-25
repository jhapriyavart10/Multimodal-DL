import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import PTBXLDataset, get_train_val_test_split
from models.ecg_model import ECGCNN
from models.metadata_model import MetadataModel
from fusion.adaptive_fusion import AdaptiveFusion
import config

def load_models(device, checkpoint_path='models/best_model.pth'):
    # Initialize models with same architecture as training
    ecg_model = ECGCNN(input_channels=12, base_filters=64).to(device)
    meta_model = MetadataModel(input_dim=2, hidden_dim=64, output_dim=32).to(device)
    
    # We need to know num_classes (could be passed or hardcoded if known)
    # Ideally should be saved in checkpoint, but let's assume standard PTB-XL classes
    # For now, we'll dummy initialize fusion and load state dict
    # Warning: Fusion model initialization depends on num_classes
    
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint not found at {checkpoint_path}. Please train model first.")
        return None, None, None

    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Infer num_classes from last layer of fusion model in checkpoint
    # 'classifier.3.weight' shape is [num_classes, hidden_dim//2]
    num_classes = checkpoint['fusion_state_dict']['classifier.3.weight'].shape[0]
    
    fusion_model = AdaptiveFusion(
        ecg_dim=512, # 64*8
        meta_dim=32,
        num_classes=num_classes
    ).to(device)

    ecg_model.load_state_dict(checkpoint['ecg_state_dict'])
    meta_model.load_state_dict(checkpoint['meta_state_dict'])
    fusion_model.load_state_dict(checkpoint['fusion_state_dict'])
    
    ecg_model.eval()
    meta_model.eval()
    fusion_model.eval()
    
    return ecg_model, meta_model, fusion_model

def evaluate_condition(ecg_model, meta_model, fusion_model, loader, device, condition='baseline'):
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in loader:
            signals = batch['signal'].to(device)
            meta = batch['metadata'].to(device)
            labels = batch['label'].cpu().numpy()

            # Simulate Missing Data
            if condition == 'missing_ecg':
                # Replace signals with zeros
                signals = torch.zeros_like(signals)
            elif condition == 'missing_meta':
                # Replace metadata with zeros (representing mean after normalization)
                meta = torch.zeros_like(meta)
            
            # Forward pass
            ecg_feats = ecg_model(signals)
            meta_feats = meta_model(meta)
            logits, weights = fusion_model(ecg_feats, meta_feats)
            
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float().cpu().numpy()
            
            all_preds.append(preds)
            all_labels.append(labels)
            
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro')
    
    return acc, f1

def run_tests():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running robustness tests on {device}")
    
    # 1. Load Data (Test Set)
    DATA_PATH = getattr(config, 'DATA_PATH', 'dataset/ptb-xl-1.0.3')
    try:
        dataset = PTBXLDataset(data_path=DATA_PATH, sampling_rate=100)
        _, _, test_ds = get_train_val_test_split(dataset)
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # 2. Load Models
    ecg_model, meta_model, fusion_model = load_models(device)
    if ecg_model is None:
        return

    # 3. Define Scenarios
    scenarios = ['baseline', 'missing_ecg', 'missing_meta']
    results = {}

    print("\n--- Robustness Evaluation ---")
    print(f"{'Scenario':<15} | {'Accuracy':<10} | {'F1 Score':<10}")
    print("-" * 40)

    for scenario in scenarios:
        acc, f1 = evaluate_condition(ecg_model, meta_model, fusion_model, test_loader, device, condition=scenario)
        results[scenario] = {'acc': acc, 'f1': f1}
        print(f"{scenario:<15} | {acc:.4f}     | {f1:.4f}")
    
    # 4. Analyze Degradation
    base_f1 = results['baseline']['f1']
    print("\n--- Degradation Analysis ---")
    for scenario in scenarios:
        if scenario == 'baseline': continue
        diff = base_f1 - results[scenario]['f1']
        pct_drop = (diff / base_f1) * 100 if base_f1 > 0 else 0
        print(f"Drop in F1 when {scenario}: {diff:.4f} ({pct_drop:.2f}%)")

if __name__ == "__main__":
    run_tests()
