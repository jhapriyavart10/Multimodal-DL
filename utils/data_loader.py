import os
import ast
import numpy as np
import pandas as pd
import wfdb
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

class PTBXLDataset(Dataset):
    def __init__(self, data_path, database_csv='ptbxl_database.csv', scp_statements_csv='scp_statements.csv', sampling_rate=100, transform=None):
        """
        Args:
            data_path (str): Path to the PTB-XL dataset folder.
            database_csv (str): Name of the CSV file containing metadata.
            sampling_rate (int): Sampling rate to use (100 or 500).
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.data_path = data_path
        self.sampling_rate = sampling_rate
        self.transform = transform
        
        # Load and preprocess metadata
        self.df, self.labels, self.mlb = load_and_preprocess_metadata(data_path, database_csv, scp_statements_csv)
        self.classes = self.mlb.classes_
        
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        row = self.df.iloc[idx]
        
        # Determine filename based on sampling rate
        if self.sampling_rate == 100:
            filename = row['filename_lr']
        else:
            filename = row['filename_hr']
            
        # Load ECG signal
        # wfdb.rdsamp returns (signals, fields)
        signal_path = os.path.join(self.data_path, filename)
        # Check if file exists to avoid crashing
        if not os.path.exists(signal_path + '.dat'):
             # Handle missing file gracefully or raise error
             raise FileNotFoundError(f"ECG file not found: {signal_path}")

        try:
            signal, meta = wfdb.rdsamp(signal_path)
        except Exception as e:
            print(f"Error loading {signal_path}: {e}")
            signal = np.zeros((1000 if self.sampling_rate==100 else 5000, 12)) # Fallback shape
        
        # Normalize signal (Standardization per recording)
        # Using simple calculation to avoid overhead of creating StandardScaler each time
        mean = np.mean(signal, axis=0)
        std = np.std(signal, axis=0)
        signal = (signal - mean) / (std + 1e-8)
        
        # Extract metadata features [age_normalized, sex_encoded]
        # Preprocessing is already done in load_and_preprocess_metadata
        meta_features = np.array([row['age_norm'], row['sex_enc']], dtype=np.float32)
        
        # Get labels
        label = self.labels[idx].astype(np.float32)
        
        # Convert to tensors
        signal = torch.tensor(signal, dtype=torch.float32).permute(1, 0) # (Channels, Time)
        meta_features = torch.tensor(meta_features, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.float32)
        
        sample = {
            'signal': signal,
            'metadata': meta_features,
            'label': label
        }
        
        if self.transform:
            sample = self.transform(sample)
            
        return sample

def load_and_preprocess_metadata(data_path, database_csv, scp_statements_csv):
    """
    Loads and preprocesses PTB-XL metadata.
    
    1. Loads database and scp_statements.
    2. Aggregates diagnostic labels to superclasses.
    3. Imputes missing age.
    4. Encodes sex.
    5. Normalizes age.
    """
    df = pd.read_csv(os.path.join(data_path, database_csv), index_col='ecg_id')
    df.scp_codes = df.scp_codes.apply(lambda x: ast.literal_eval(x))

    # Load scp_statements.csv (diagnostic class mapping)
    scp_path = os.path.join(data_path, scp_statements_csv)
    if os.path.exists(scp_path):
        agg_df = pd.read_csv(scp_path, index_col=0)
        agg_df = agg_df[agg_df.diagnostic == 1] # Use only diagnostic codes
        
        def aggregate_diagnostic(y_dic):
            tmp = []
            for key in y_dic.keys():
                if key in agg_df.index:
                    cls = agg_df.loc[key].diagnostic_class
                    if isinstance(cls, str):
                        tmp.append(cls)
            return list(set(tmp))
            
        df['diagnostic_superclass'] = df.scp_codes.apply(aggregate_diagnostic)
    else:
        # Fallback if scp_statements.csv is missing: use raw codes
        print("Warning: scp_statements.csv not found. Using raw scp_codes keys.")
        df['diagnostic_superclass'] = df.scp_codes.apply(lambda x: list(x.keys()))

    # Encode labels
    mlb = MultiLabelBinarizer()
    labels = mlb.fit_transform(df['diagnostic_superclass'])
    
    # Handle missing age values (Imputation)
    mean_age = df['age'].mean()
    df['age'] = df['age'].fillna(mean_age)
    
    # Encode sex column (0: Male, 1: Female)
    # Assuming sex is 0/1 in dataset, if 'Male'/'Female' convert first
    # PTB-XL 'sex': 0=Male, 1=Female usually.
    # To be safe against strings:
    # df['sex'] = df['sex'].map({'Male': 0, 'Female': 1, 0:0, 1:1})
    df['sex_enc'] = df['sex'].fillna(0).astype(int)

    # Normalize age feature
    scaler = StandardScaler()
    df['age_norm'] = scaler.fit_transform(df[['age']])
    
    return df, labels, mlb


def get_train_val_test_split(dataset, test_fold=10, val_fold=9):
    """
    Splits the PTB-XL dataset based on the 'strat_fold' column.
    
    Args:
        dataset (PTBXLDataset): The full dataset.
        test_fold (int): The fold number to use for testing.
        val_fold (int): The fold number to use for validation.
        
    Returns:
        train_ds, val_ds, test_ds (Subset or filtered datasets)
    """
    # Note: To return PyTorch Subsets, we need indices.
    # Since the dataset logic is tied to the internal dataframe, 
    # it's often easier to create subsets of the dataframe indices.
    
    df = dataset.df
    
    # PTB-XL recommends folds 1-8 for train, 9 for val, 10 for test
    train_indices = np.where((df['strat_fold'] != test_fold) & (df['strat_fold'] != val_fold))[0]
    val_indices = np.where(df['strat_fold'] == val_fold)[0]
    test_indices = np.where(df['strat_fold'] == test_fold)[0]
    
    from torch.utils.data import Subset
    
    train_ds = Subset(dataset, train_indices)
    val_ds = Subset(dataset, val_indices)
    test_ds = Subset(dataset, test_indices)
    
    return train_ds, val_ds, test_ds
