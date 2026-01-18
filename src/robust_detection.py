
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
from sklearn.inspection import permutation_importance
import logging
import sys

# Configure Logging
logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stdout)

def robust_pipeline():
    logging.info("Loading Data...")
    df = pd.read_csv('supply_chain_cloud_attacks_dataset.csv')
    
    # --- 1. Identify and Drop Leakage & ID Features ---
    # These often contain the answer (e.g., checksum calculated implies it was checked)
    # or are unique IDs that lead to overfitting.
    leakage_candidates = ['checksum_valid', 'signed_commit', 'unknown_binary_hash'] 
    
    # ID columns that provide no generalizable info
    id_cols = [
        'event_time', 'commit_id', 'repo_id', 'actor_id', 'user_id', 
        'resource_id', 'ip_address', 'device_fingerprint', 'request_id', 'session_id'
    ]
    
    # Combine drops
    cols_to_drop = [c for c in leakage_candidates + id_cols if c in df.columns]
    
    logging.info(f"Removing Potential Leakage/ID features: {cols_to_drop}")
    df_clean = df.drop(columns=cols_to_drop)
    
    # --- 2. Target Handling ---
    target_col = 'is_supply_chain_attack'
    # Ensure boolean/string target is int
    if df_clean[target_col].dtype == 'object':
        df_clean[target_col] = df_clean[target_col].map({'True': 1, 'False': 0, 'true': 1, 'false': 0})
    df_clean[target_col] = df_clean[target_col].fillna(0).astype(int)
    
    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]
    
    # --- 3. Train-Test Split (BEFORE Preprocessing) ---
    # Critical to prevent data leakage from encoder/scaler fitting
    logging.info("Splitting Data (80% Train, 20% Test)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    # --- 4. Preprocessing (Fit on Train, Transform Test) ---
    # Handle Categoricals (Label Encoding)
    # Note: For tree models, Label Encoding is often sufficient. 
    # For linear models, OneHot is better, but XGBoost handles integer-coded cats well.
    cat_cols = X_train.select_dtypes(include=['object', 'bool']).columns.tolist()
    
    # We use a custom function to handle 'unknown' categories in Test that weren't in Train
    class SafeLabelEncoder:
        def __init__(self):
            self.le = LabelEncoder()
            self.classes_ = None

        def fit(self, data):
            self.le.fit(data.astype(str))
            self.classes_ = set(self.le.classes_)

        def transform(self, data):
            # Replace unseen labels with a placeholder or mostly frequent one
            # Ideally we'd map to 'Unknown', but let's just use the first class to avoid errors 
            # or map to a specific 'Unknown' if we planned ahead.
            # Simple approach: map unseen to -1, then shift everything +1.
            # Better approach for this demo: just map unseen to the most frequent or 0.
            new_data = data.astype(str).apply(lambda x: x if x in self.classes_ else next(iter(self.classes_)))
            return self.le.transform(new_data)

        def fit_transform(self, data):
            self.fit(data)
            return self.transform(data)

    logging.info("Encoding Categorical Features...")
    for col in cat_cols:
        le = SafeLabelEncoder()
        X_train[col] = le.fit_transform(X_train[col])
        X_test[col] = le.transform(X_test[col])
        
    # --- 5. Feature Scaling (Not strictly needed for XGBoost, but good practice) ---
    # Skipping scaling for XGBoost interpretation unless needed. Trees are scale-invariant.
    
    # --- 6. Train XGBoost with Class Weighting ---
    logging.info("Training XGBoost (robust config)...")
    
    # Calculate scale_pos_weight
    # ratio = current_neg / current_pos
    num_neg = (y_train == 0).sum()
    num_pos = (y_train == 1).sum()
    scale_pos_weight = num_neg / num_pos
    
    logging.info(f"Class Imbalance: Neg={num_neg}, Pos={num_pos}, Ratio={scale_pos_weight:.2f}")
    
    xgb = XGBClassifier(
        n_estimators=200, 
        max_depth=5, 
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,  # Handle Imbalance
        use_label_encoder=False, 
        eval_metric='logloss', 
        random_state=42, 
        n_jobs=-1,
        importance_type='gain' # For feature importance
    )
    
    xgb.fit(X_train, y_train)
    
    # --- 7. Evaluation ---
    logging.info("Evaluating...")
    y_pred = xgb.predict(X_test)
    y_scores = xgb.predict_proba(X_test)[:, 1]
    
    # Metrics
    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred),
        'ROC-AUC': roc_auc_score(y_test, y_scores),
        'PR-AUC': average_precision_score(y_test, y_scores)
    }
    
    print("\n" + "="*40)
    print("ROBUST XGBOOST RESULTS")
    print("="*40)
    for k, v in metrics.items():
        print(f"{k:<15} : {v:.4f}")
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # --- 8. Leakage Verification (Feature Importance) ---
    print("\n" + "="*40)
    print("TOP 10 FEATURES (Gain)")
    print("="*40)
    
    importance = pd.Series(xgb.feature_importances_, index=X_train.columns)
    importance = importance.sort_values(ascending=False).head(10)
    print(importance)

    # Sanity Check: If Top 1 feature has > 0.8 importance, it's suspicious.
    if importance.iloc[0] > 0.5:
        print("\nWARNING: Top feature dominance suggests possible leakage remaining.")
    else:
        print("\nFeature distribution looks balanced (No single dominant leaker).")

if __name__ == "__main__":
    robust_pipeline()
