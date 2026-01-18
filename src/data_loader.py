
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import logging

class SupplyChainDataset(Dataset):
    def __init__(self, sequences, targets):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]

def load_and_preprocess_data(filepath, sequence_length=0):
    logging.info(f"Reading CSV from {filepath}...")
    df = pd.read_csv(filepath)
    
    # 0. Clean Column Names
    df.columns = df.columns.str.strip()
    
    # 1. Sort by Time (CRITICAL for non-leakage)
    if 'event_time' in df.columns:
        df['event_time'] = pd.to_datetime(df['event_time'])
        df = df.sort_values('event_time').reset_index(drop=True)
        # We drop event_time later, but keep order
    
    # 2. Drop Obvious Leakage & High-Leakage IDs
    leakage_cols = ['request_id', 'session_id', 'checksum_valid', 'signed_commit', 'unknown_binary_hash']
    present_drop = [c for c in leakage_cols if c in df.columns]
    if present_drop:
        df = df.drop(columns=present_drop)
        logging.info(f"Dropped leakage columns: {present_drop}")

    target_col = 'is_supply_chain_attack'
    # Handle Target
    if df[target_col].dtype == 'object':
        df[target_col] = df[target_col].astype(str).map({'True': 1, 'False': 0, 'true': 1, 'false': 0})
    df[target_col] = df[target_col].fillna(0).astype(int)

    # 3. SPLIT DATA FIRST (Time-Based)
    # 70% Train, 15% Val, 15% Test
    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    
    logging.info(f"Time-Based Split: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")

    # 4. Feature Engineering (Fit on Train, Apply to All)
    # Drop time col if exists
    if 'event_time' in train_df.columns:
        train_df = train_df.drop(columns=['event_time'])
        val_df = val_df.drop(columns=['event_time'])
        test_df = test_df.drop(columns=['event_time'])

    id_cols = ['commit_id', 'repo_id', 'actor_id', 'user_id', 'resource_id', 'ip_address', 'device_fingerprint']
    
    for col in id_cols:
        if col in train_df.columns:
            # Fit: Get frequencies from TRAIN
            freq_map = train_df[col].value_counts(normalize=True).to_dict()
            
            # Transform: Map and fill unknown with 0
            train_df[col] = train_df[col].map(freq_map).fillna(0)
            val_df[col] = val_df[col].map(freq_map).fillna(0)
            test_df[col] = test_df[col].map(freq_map).fillna(0)
            
            # Rename for clarity
            train_df.rename(columns={col: f'{col}_freq'}, inplace=True)
            val_df.rename(columns={col: f'{col}_freq'}, inplace=True)
            test_df.rename(columns={col: f'{col}_freq'}, inplace=True)

    # Label Encode remaining object columns to ensure numeric output
    categorical_cols = train_df.select_dtypes(include=['object']).columns.tolist()
    if target_col in categorical_cols: categorical_cols.remove(target_col)

    for col in categorical_cols:
        le = LabelEncoder()
        # Handle unknown labels in test/val by fitting on train and mapping manually or using a robust encoder
        # Simple approach: Convert to string, fit LE on Train, map. For unseen, use a default code.
        # Ideally we use OrdinalEncoder with handle_unknown, but let's stick to pandas map for simplicity
        
        train_values = train_df[col].astype(str).unique()
        le.fit(train_values)
        
        # Create map
        le_map = dict(zip(le.classes_, le.transform(le.classes_)))
        
        # Apply
        train_df[col] = train_df[col].astype(str).map(le_map).fillna(-1).astype(int)
        val_df[col] = val_df[col].astype(str).map(le_map).fillna(-1).astype(int)
        test_df[col] = test_df[col].astype(str).map(le_map).fillna(-1).astype(int)
    # Identify columns
    # We explicitly exclude object/bool/categorical types to avoid errors
    numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Exclude target and any cols that might have been misidentified
    exclude_cols = [target_col]
    
    # Ensure no leftover categorical columns are in numeric_cols
    for col in numeric_cols[:]:
        if train_df[col].dtype == 'object' or train_df[col].nunique() < 2: # Constants or objects
             numeric_cols.remove(col)
        elif col in exclude_cols:
             numeric_cols.remove(col)
    
    # Impute (Mean from Train)
    if numeric_cols:
        imputer = SimpleImputer(strategy='mean')
        train_df[numeric_cols] = imputer.fit_transform(train_df[numeric_cols])
        val_df[numeric_cols] = imputer.transform(val_df[numeric_cols])
        test_df[numeric_cols] = imputer.transform(test_df[numeric_cols])
        
        # Scale (Fit on Train)
        scaler = StandardScaler()
        train_df[numeric_cols] = scaler.fit_transform(train_df[numeric_cols])
        val_df[numeric_cols] = scaler.transform(val_df[numeric_cols])
        test_df[numeric_cols] = scaler.transform(test_df[numeric_cols])

    # 6. Separate X and y
    X_train = train_df.drop(columns=[target_col]).values.astype(np.float32)
    y_train = train_df[target_col].values.astype(np.float32)
    
    X_val = val_df.drop(columns=[target_col]).values.astype(np.float32)
    y_val = val_df[target_col].values.astype(np.float32)
    
    X_test = test_df.drop(columns=[target_col]).values.astype(np.float32)
    y_test = test_df[target_col].values.astype(np.float32)

    # 7. Sequence Handling (if needed)
    # If using tabular models (seq_len=0), we return data as is.
    if sequence_length == 0:
        return (X_train, y_train), (X_val, y_val), (X_test, y_test), {'num_features': X_train.shape[1]}

    # If sequences required (RNN/Transformer), create windows
    # Note: This is expensive and simple looping is slow, but functional for this size
    def create_sequences(features, target, seq_len):
        Xs, ys = [], []
        for i in range(len(features) - seq_len):
            Xs.append(features[i:i+seq_len])
            ys.append(target[i+seq_len])
        return np.array(Xs), np.array(ys)

    X_train_seq, y_train_seq = create_sequences(X_train, y_train, sequence_length)
    X_val_seq, y_val_seq = create_sequences(X_val, y_val, sequence_length)
    X_test_seq, y_test_seq = create_sequences(X_test, y_test, sequence_length)

    return (X_train_seq, y_train_seq), (X_val_seq, y_val_seq), (X_test_seq, y_test_seq), {'num_features': X_train.shape[1]}

def create_dataloaders(train_data, val_data, test_data, batch_size=32):
    train_loader = DataLoader(SupplyChainDataset(train_data[0], train_data[1]), batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(SupplyChainDataset(val_data[0], val_data[1]), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(SupplyChainDataset(test_data[0], test_data[1]), batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader
