
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import SGDOneClassSVM
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, f1_score, precision_recall_curve
import xgboost as xgb
import logging
import sys

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stdout)

def load_and_preprocess(filepath):
    logging.info(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # 1. Remove non-informative ID/timestamp features
    cols_to_drop = [
        'event_time', 'commit_id', 'repo_id', 'actor_id', 'user_id', 
        'resource_id', 'ip_address', 'device_fingerprint', 'unknown_binary_hash', 
        'request_id', 'session_id', 'checksum_valid', 'signed_commit'
    ]
    cols_to_drop = [c for c in cols_to_drop if c in ['event_time', 'commit_id', 'repo_id', 'actor_id', 'user_id', 'resource_id', 'ip_address', 'device_fingerprint', 'unknown_binary_hash', 'request_id', 'session_id']]
    
    present_drop = [c for c in cols_to_drop if c in df.columns]
    df = df.drop(columns=present_drop)
    logging.info(f"Dropped columns: {present_drop}")

    # 2. Handle Target
    target_col = 'is_supply_chain_attack'
    if target_col not in df.columns:
        raise ValueError("Target column not found!")
    
    df[target_col] = df[target_col].astype(str).map({'True': 1, 'False': 0, 'true': 1, 'false': 0, '1': 1, '0': 0})
    df[target_col] = df[target_col].fillna(0).astype(int)
    
    y = df[target_col]
    X = df.drop(columns=[target_col])
    
    # 3. Encode Categoricals
    cat_cols = X.select_dtypes(include=['object', 'bool']).columns
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        
    # 4. Feature Scaling
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)
    
    return X_scaled, y

def get_best_f1(y_true, y_scores):
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    return f1_scores[best_idx], recall[best_idx], precision[best_idx]

def run_pipeline():
    filepath = 'supply_chain_cloud_attacks_dataset.csv'
    X, y = load_and_preprocess(filepath)
    
    attack_ratio = y.mean()
    
    # Train AD on Normal only
    X_normal = X[y == 0]
    X_train_ad, X_test_normal = train_test_split(X_normal, test_size=0.3, random_state=42)
    X_test_anom = X[y == 1]
    
    X_test_ad = pd.concat([X_test_normal, X_test_anom])
    y_test_ad = pd.concat([pd.Series(0, index=X_test_normal.index), 
                           pd.Series(1, index=X_test_anom.index)])
    
    results = []

    # 1. Isolation Forest
    iso = IsolationForest(contamination=0.01, random_state=42, n_jobs=-1)
    iso.fit(X_train_ad)
    y_scores_iso = -iso.decision_function(X_test_ad)
    
    roc_iso = roc_auc_score(y_test_ad, y_scores_iso)
    pr_iso = average_precision_score(y_test_ad, y_scores_iso)
    f1_iso, rec_iso, _ = get_best_f1(y_test_ad, y_scores_iso)
    results.append({'Model': 'Isolation Forest', 'ROC-AUC': roc_iso, 'PR-AUC': pr_iso, 'Best F1': f1_iso, 'Recall': rec_iso})

    # 2. One-Class SVM (SGD)
    feature_map = Nystroem(gamma=0.1, random_state=42, n_components=100)
    X_train_mapped = feature_map.fit_transform(X_train_ad)
    X_test_mapped = feature_map.transform(X_test_ad)
    
    sgdoc = SGDOneClassSVM(nu=0.01, random_state=42)
    sgdoc.fit(X_train_mapped)
    y_scores_svm = -sgdoc.decision_function(X_test_mapped)
    
    roc_svm = roc_auc_score(y_test_ad, y_scores_svm)
    pr_svm = average_precision_score(y_test_ad, y_scores_svm)
    f1_svm, rec_svm, _ = get_best_f1(y_test_ad, y_scores_svm)
    results.append({'Model': 'One-Class SVM (SGD)', 'ROC-AUC': roc_svm, 'PR-AUC': pr_svm, 'Best F1': f1_svm, 'Recall': rec_svm})

    # 3. XGBoost
    X_train_sup, X_test_sup, y_train_sup, y_test_sup = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', verbosity=0, random_state=42)
    xgb_model.fit(X_train_sup, y_train_sup)
    y_scores_xgb = xgb_model.predict_proba(X_test_sup)[:, 1]
    
    roc_xgb = roc_auc_score(y_test_sup, y_scores_xgb)
    pr_xgb = average_precision_score(y_test_sup, y_scores_xgb)
    f1_xgb, rec_xgb, _ = get_best_f1(y_test_sup, y_scores_xgb)
    results.append({'Model': 'XGBoost', 'ROC-AUC': roc_xgb, 'PR-AUC': pr_xgb, 'Best F1': f1_xgb, 'Recall': rec_xgb})

    # Write results
    with open('final_metrics.txt', 'w') as f:
        f.write(f"{'Model':<25} | {'ROC-AUC':<8} | {'PR-AUC':<8} | {'Best F1':<8} | {'Recall':<8}\n")
        f.write("-" * 65 + "\n")
        for res in results:
            f.write(f"{res['Model']:<25} | {res['ROC-AUC']:.4f}   | {res['PR-AUC']:.4f}   | {res['Best F1']:.4f}   | {res['Recall']:.4f}   \n")
        f.write("-" * 65 + "\n")

    print("Done. Results saved to final_metrics.txt")

if __name__ == "__main__":
    run_pipeline()
