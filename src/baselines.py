from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
import pandas as pd
import numpy as np

def train_evaluate_baselines(X_train, y_train, X_val, y_val, X_test, y_test):
    # Flatten inputs
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_val_flat = X_val.reshape(X_val.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    # Calculate scale_pos_weight for XGBoost (based on y_train which might be SMOTEd or original)
    # If SMOTE is applied, ratio is ~1. If not, it helps.
    num_neg = (y_train == 0).sum()
    num_pos = (y_train == 1).sum()
    scale_pos_weight = num_neg / num_pos if num_pos > 0 else 1.0
    
    from imblearn.ensemble import BalancedRandomForestClassifier
    
    models = {
        # BalancedRandomForestClassifier automatically downsamples the majority class for each tree
        "Balanced RF": BalancedRandomForestClassifier(n_estimators=100, max_depth=10, sampling_strategy='auto', 
                                                      replacement=False, random_state=42, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight='balanced', random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=5, scale_pos_weight=scale_pos_weight, 
                                 use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=-1)
    }
    
    results = []
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_flat, y_train)
        
        # 1. Find optimal threshold on Validation set
        y_val_prob = model.predict_proba(X_val_flat)[:, 1]
        
        best_thresh = 0.5
        best_f1 = 0.0
        thresholds = np.arange(0.1, 0.9, 0.05)
        
        for thresh in thresholds:
            y_val_pred = (y_val_prob > thresh).astype(int)
            f1 = f1_score(y_val, y_val_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = thresh
        
        print(f"  Best threshold for {name}: {best_thresh:.2f} (Val F1: {best_f1:.4f})")
        
        # 2. Evaluate on Test set using best threshold
        y_test_prob = model.predict_proba(X_test_flat)[:, 1]
        y_test_pred = (y_test_prob > best_thresh).astype(int)
        
        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_test_pred),
            "Precision": precision_score(y_test, y_test_pred, zero_division=0),
            "Recall": recall_score(y_test, y_test_pred, zero_division=0),
            "F1-Score": f1_score(y_test, y_test_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_test_prob),
            "PR-AUC": average_precision_score(y_test, y_test_prob)
        }
        results.append(metrics)
        
    return pd.DataFrame(results)
