from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pandas as pd

def train_evaluate_baselines(X_train, y_train, X_test, y_test):
    # Flatten inputs: (samples, seq_len, features) -> (samples, seq_len * features)
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)
    
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=10, max_depth=10, random_state=42, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=10, max_depth=5, use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=-1)
    }
    
    results = []
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_flat, y_train)
        
        y_pred = model.predict(X_test_flat)
        y_prob = model.predict_proba(X_test_flat)[:, 1] if hasattr(model, "predict_proba") else y_pred
        
        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_prob)
        }
        results.append(metrics)
        
    return pd.DataFrame(results)
