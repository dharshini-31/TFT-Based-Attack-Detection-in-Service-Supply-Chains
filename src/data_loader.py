import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

class SupplyChainDataset(Dataset):
    def __init__(self, sequences, targets):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]

def load_and_preprocess_data(filepath, sequence_length=30):
    df = pd.read_csv(filepath)
    
    # 1. Date Parsing
    if 'event_time' in df.columns:
        df['event_time'] = pd.to_datetime(df['event_time'])
        df = df.sort_values('event_time').reset_index(drop=True)
    
    # 2. Target Encoding
    target_col = 'is_supply_chain_attack'
    if df[target_col].dtype == 'object':
        df[target_col] = df[target_col].astype(str).map({'True': 1, 'False': 0, 'true': 1, 'false': 0})
    df[target_col] = df[target_col].fillna(0).astype(int)

    # 3. Feature Selection & Engineering
    # Extract time features
    if 'event_time' in df.columns:
        df['hour'] = df['event_time'].dt.hour
        df['day_of_week'] = df['event_time'].dt.dayofweek
        df = df.drop(columns=['event_time'])

    # Identify columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    
    # Remove target from features
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    
    # 4. Handling Missing Values
    # Numeric: Mean imputation
    num_imputer = SimpleImputer(strategy='mean')
    df[numeric_cols] = num_imputer.fit_transform(df[numeric_cols])
    
    # Categorical: Fill with 'Unknown'
    df[categorical_cols] = df[categorical_cols].fillna('Unknown')

    # 5. Encoding & Scaling
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
        numeric_cols.append(col) # Treat encoded categorical as numeric for simplicity in this baseline

    scaler = StandardScaler()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    # 6. Sequence Generation
    features = df[numeric_cols].values
    target = df[target_col].values
    
    X, y = [], []
    for i in range(len(features) - sequence_length):
        X.append(features[i:i+sequence_length])
        y.append(target[i+sequence_length]) # Next step prediction or classification for current window

    return np.array(X), np.array(y), label_encoders, scaler, {'num_features': len(numeric_cols)}

def create_dataloaders(X, y, batch_size=32, split_ratios=(0.7, 0.15, 0.15)):
    dataset_size = len(X)
    train_size = int(dataset_size * split_ratios[0])
    val_size = int(dataset_size * split_ratios[1])
    
    # Time-based split (no shuffling)
    X_train, X_val, X_test = X[:train_size], X[train_size:train_size+val_size], X[train_size+val_size:]
    y_train, y_val, y_test = y[:train_size], y[train_size:train_size+val_size], y[train_size+val_size:]
    
    train_loader = DataLoader(SupplyChainDataset(X_train, y_train), batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(SupplyChainDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(SupplyChainDataset(X_test, y_test), batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader
