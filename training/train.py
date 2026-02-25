import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# Add parent directory to path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import PTBXLDataset, get_train_val_test_split
from models.ecg_model import ECGCNN
from models.metadata_model import MetadataModel
from fusion.adaptive_fusion import AdaptiveFusion
import config

def train_model():
    # 1. Setup Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 2. Hyperparameters
    BATCH_SIZE = getattr(config, 'BATCH_SIZE', 32)
    LEARNING_RATE = getattr(config, 'LEARNING_RATE', 0.001)
    EPOCHS = getattr(config, 'EPOCHS', 10)
    DATA_PATH = 'dataset/ptb-xl-1.0.3' # Update this path to where you extracted the dataset

    # 3. Load Data
    print("Loading dataset...")
    # Ensure raw data is in the correct path or update DATA_PATH
    try:
        dataset = PTBXLDataset(data_path=DATA_PATH, sampling_rate=100)
    except Exception as e:
        print(f"Error loading dataset from {DATA_PATH}: {e}")
        print("Please download and extract PTB-XL dataset to the 'dataset' folder.")
        return

    train_ds, val_ds, test_ds = get_train_val_test_split(dataset)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 4. Initialize Models
    ecg_model = ECGCNN(input_channels=12, base_filters=64).to(device)
    meta_model = MetadataModel(input_dim=2, hidden_dim=64, output_dim=32).to(device)
    
    # Check output dim of ECG model (flattened size)
    # 12 channels * last filter count (512) = 6144 ?? No, it uses global pooling.
    # The ECGCNN returns (Batch, base_filters*8). Default base=64 -> 64*8 = 512.
    ecg_output_dim = 64 * 8 
    
    # Fusion Model
    num_classes = len(dataset.classes)
    fusion_model = AdaptiveFusion(
        ecg_dim=ecg_output_dim, 
        meta_dim=32, # Output of MetadataModel 
        num_classes=num_classes
    ).to(device)

    # 5. Optimizer and Loss
    params = list(ecg_model.parameters()) + list(meta_model.parameters()) + list(fusion_model.parameters())
    optimizer = optim.Adam(params, lr=LEARNING_RATE)
    criterion = nn.BCEWithLogitsLoss()

    best_val_f1 = 0.0

    # 6. Training Loop
    print("Starting training...")
    for epoch in range(EPOCHS):
        ecg_model.train()
        meta_model.train()
        fusion_model.train()
        
        running_loss = 0.0
        
        for batch_idx, batch in enumerate(train_loader):
            signals = batch['signal'].to(device)
            meta = batch['metadata'].to(device)
            labels = batch['label'].to(device)

            optimizer.zero_grad()

            # Forward pass
            ecg_feats = ecg_model(signals)
            meta_feats = meta_model(meta)
            logits, weights = fusion_model(ecg_feats, meta_feats)

            loss = criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}], Step [{batch_idx}/{len(train_loader)}], Loss: {loss.item():.4f}")

        avg_train_loss = running_loss / len(train_loader)
        
        # 7. Validation
        val_loss, val_acc, val_f1 = evaluate(ecg_model, meta_model, fusion_model, val_loader, criterion, device)
        
        print(f"Epoch [{epoch+1}/{EPOCHS}] Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}, Val F1: {val_f1:.4f}")

        # Save Best Model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            print("Selling new best model...")
            torch.save({
                'ecg_state_dict': ecg_model.state_dict(),
                'meta_state_dict': meta_model.state_dict(),
                'fusion_state_dict': fusion_model.state_dict(),
                'epoch': epoch,
                'f1': val_f1
            }, 'models/best_model.pth')

def evaluate(ecg_model, meta_model, fusion_model, loader, criterion, device):
    ecg_model.eval()
    meta_model.eval()
    fusion_model.eval()
    
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in loader:
            signals = batch['signal'].to(device)
            meta = batch['metadata'].to(device)
            labels = batch['label'].to(device)

            ecg_feats = ecg_model(signals)
            meta_feats = meta_model(meta)
            logits, weights = fusion_model(ecg_feats, meta_feats)

            loss = criterion(logits, labels)
            running_loss += loss.item()
            
            # Apply sigmoid for multi-label prediction
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    
    avg_loss = running_loss / len(loader)
    
    # Calculate metrics (Macro F1 is common for multi-label)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='macro') # 'micro' or 'samples' also valid options depending on goal
    
    return avg_loss, acc, f1

if __name__ == "__main__":
    train_model()
