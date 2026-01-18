import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
import logging

def train_tft(model, train_loader, val_loader, epochs=10, device='cpu', pos_weight=None):
    # Use BCEWithLogitsLoss for numerical stability and class weighting
    if pos_weight is not None:
        pos_weight_tensor = torch.tensor([pos_weight], device=device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    else:
        criterion = nn.BCEWithLogitsLoss()
        
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    model.to(device)
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device).unsqueeze(1)
            optimizer.zero_grad()
            output = model(X) # Logits
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        # Validation
        val_loss = 0
        model.eval()
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device).unsqueeze(1)
                output = model(X)
                loss = criterion(output, y)
                val_loss += loss.item()
                
        logging.info(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss/len(train_loader):.4f} - Val Loss: {val_loss/len(val_loader):.4f}")

    return model

def tune_threshold(model, val_loader, device='cpu'):
    model.eval()
    y_true = []
    y_scores = []
    
    with torch.no_grad():
        for X, y in val_loader:
            X = X.to(device)
            # Output is logits, apply sigmoid for prob
            output = torch.sigmoid(model(X)).cpu()
            y_true.extend(y.numpy())
            y_scores.extend(output.numpy())
            
    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    
    best_threshold = 0.5
    best_f1 = 0.0
    
    # Search thresholds
    thresholds = np.arange(0.1, 0.9, 0.05)
    for thresh in thresholds:
        y_pred = (y_scores > thresh).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh
            
    return best_threshold

def evaluate_models(model, test_loader, device='cpu', threshold=0.5):
    model.eval()
    y_true = []
    y_pred = []
    y_scores = []
    
    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            # Output is logits -> sigmoid
            output = torch.sigmoid(model(X)).cpu()
            predictions = (output > threshold).float()
            
            y_true.extend(y.numpy())
            y_pred.extend(predictions.numpy())
            y_scores.extend(output.numpy())
            
    # Metrics
    metrics = {
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, zero_division=0),
        'ROC-AUC': roc_auc_score(y_true, y_scores),
        'PR-AUC': average_precision_score(y_true, y_scores)
    }
    
    return metrics
