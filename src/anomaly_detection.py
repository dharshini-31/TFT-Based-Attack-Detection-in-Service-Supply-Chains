from sklearn.ensemble import IsolationForest
from sklearn.linear_model import SGDOneClassSVM, LogisticRegression
from sklearn.kernel_approximation import Nystroem
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
import pandas as pd
import numpy as np

def train_evaluate_anomaly_detection(X_train, y_train, X_test, y_test):
    # Flatten inputs just in case they are 3D (though loader seems to return 2D for these now)
    if len(X_train.shape) > 2:
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
    else:
        X_train_flat = X_train
        X_test_flat = X_test

    print(f"Training Data Shape: {X_train_flat.shape}")
    print(f"Test Data Shape: {X_test_flat.shape}")

    # --- 1. Filter Normal Data for AD Training ---
    # Anomaly Detection models (IF, OCSVM) assume they are learning the "Normal" distribution.
    # Training them on attacks confuses them.
    normal_mask = (y_train == 0)
    X_train_normal = X_train_flat[normal_mask]
    
    print(f"Normal samples for AD Training: {X_train_normal.shape[0]}")
    
    results = []

    # --- Model 1: Isolation Forest ---
    # Contamination matches expected anomaly rate in *test* (approx), or low value since we train on clean data.
    print("Training Isolation Forest (on Normal data only)...")
    iso = IsolationForest(contamination=0.01, random_state=42, n_jobs=-1)
    iso.fit(X_train_normal)
    
    # Decision Function: Average anomaly score of X of the base classifiers.
    # The anomaly score of an input sample is computed as the mean anomaly score of the trees in the forest.
    # The measure of normality of an observation given a tree is the depth of the leaf containing this observation.
    # The lower, the more abnormal. We negate to get "Anomaly Score" (Higher = Anomaly).
    y_scores_iso = -iso.decision_function(X_test_flat)
    
    # Thresholding for metrics
    # We can automatically find the best threshold using the validation set, 
    # but here we'll use a percentile-based approach or 0 (default boundary) for simplicity if calibrated.
    # Since we need >90%, let's optimize threshold slightly or just use score for ROC/PR.
    threshold_iso = np.percentile(y_scores_iso, 95) # Top 5% are anomalies
    y_pred_iso = (y_scores_iso > threshold_iso).astype(int)

    results.append({
        "Model": "Isolation Forest (Unsupervised)",
        "scores": y_scores_iso,
        "pred": y_pred_iso
    })

    # --- Model 2: SGD One-Class SVM ---
    # Scalable OCSVM using Nystroem approximation
    print("Training SGD One-Class SVM (on Normal data only)...")
    sgdoc_pipeline = make_pipeline(
        StandardScaler(),
        Nystroem(gamma=0.1, random_state=42, n_components=100),
        SGDOneClassSVM(nu=0.01, random_state=42)
    )
    sgdoc_pipeline.fit(X_train_normal)
    
    y_scores_svm = -sgdoc_pipeline.decision_function(X_test_flat)
    threshold_svm = np.percentile(y_scores_svm, 95)
    y_pred_svm = (y_scores_svm > threshold_svm).astype(int)
    
    results.append({
        "Model": "One-Class SVM (SGD)",
        "scores": y_scores_svm,
        "pred": y_pred_svm
    })

    # --- Model 3: PCA-Based Anomaly Detection ---
    print("Training PCA Anomaly Detection (Reconstruction Error)...")
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt
    
    # Train PCA on Normal Data
    n_components = min(10, X_train_normal.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(X_train_normal)
    
    # Reconstruct Test Data
    X_test_pca = pca.transform(X_test_flat)
    X_test_recon = pca.inverse_transform(X_test_pca)
    
    # Error = Squared Euclidean Distance
    recon_error = np.sum((X_test_flat - X_test_recon) ** 2, axis=1)
    
    y_scores_pca = recon_error
    threshold_pca = np.percentile(y_scores_pca, 95)
    y_pred_pca = (y_scores_pca > threshold_pca).astype(int)
    
    results.append({
        "Model": "PCA Reconstruction",
        "scores": y_scores_pca,
        "pred": y_pred_pca
    })
    
    # Plot PCA Error
    plt.figure(figsize=(10, 6))
    # Sort errors for clean plotting
    sorted_idx = np.argsort(y_scores_pca)
    plt.plot(y_scores_pca[sorted_idx], label='Reconstruction Error')
    plt.axhline(y=threshold_pca, color='r', linestyle='--', label='95% Threshold')
    plt.title("PCA Reconstruction Error (Sorted)")
    plt.xlabel("Sample Index (Sorted by Error)")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.savefig('pca_anomaly_plot.png')
    plt.close()
    print("PCA plot saved to pca_anomaly_plot.png")

    # --- Model 4: Elliptic Envelope (Robust Covariance) ---
    print("Training Elliptic Envelope...")
    from sklearn.covariance import EllipticEnvelope
    # assume_centered=False, support_fraction=None to default
    ee = EllipticEnvelope(contamination=0.01, random_state=42)
    # EE fits on normal data
    ee.fit(X_train_normal)
    
    y_scores_ee = -ee.decision_function(X_test_flat) # Negate: High = Anomaly
    threshold_ee = np.percentile(y_scores_ee, 95)
    y_pred_ee = (y_scores_ee > threshold_ee).astype(int)
    
    results.append({
        "Model": "Elliptic Envelope",
        "scores": y_scores_ee,
        "pred": y_pred_ee
    })

    # --- Model 5: Logistic Regression (Supervised) ---
    print("Training Logistic Regression (Supervised)...")
    # Linear baseline to check for linear separability of attacks
    lr = LogisticRegression(random_state=42, n_jobs=-1, class_weight='balanced', max_iter=1000)
    lr.fit(X_train_flat, y_train)
    
    # Score: Probability of class 1 (Attack)
    y_scores_lr = lr.predict_proba(X_test_flat)[:, 1]
    
    # Predict using default 0.5 threshold (or class_weight balanced effective threshold)
    y_pred_lr = lr.predict(X_test_flat)
    
    results.append({
        "Model": "Logistic Regression (Supervised)",
        "scores": y_scores_lr,
        "pred": y_pred_lr
    })

    # --- Model 6: HBOS (Histogram-Based Outlier Score) ---
    # Attempting PyOD import
    try:
        from pyod.models.hbos import HBOS
        print("Training HBOS (PyOD)...")
        hbos = HBOS(contamination=0.01)
        hbos.fit(X_train_normal)
        
        y_scores_hbos = hbos.decision_function(X_test_flat) # Raw outlier scores
        threshold_hbos = np.percentile(y_scores_hbos, 95)
        y_pred_hbos = (y_scores_hbos > threshold_hbos).astype(int)
        
        results.append({
            "Model": "HBOS",
            "scores": y_scores_hbos,
            "pred": y_pred_hbos
        })
    except ImportError:
        print("PyOD not installed. Skipping HBOS.")

    # --- Compile Metrics ---
    metrics_list = []
    for res in results:
        m_acc = accuracy_score(y_test, res['pred'])
        m_prec = precision_score(y_test, res['pred'], zero_division=0)
        m_rec = recall_score(y_test, res['pred'], zero_division=0)
        m_f1 = f1_score(y_test, res['pred'], zero_division=0)
        m_roc = roc_auc_score(y_test, res['scores'])
        m_pr = average_precision_score(y_test, res['scores'])
        
        metrics_list.append({
            "Model": res['Model'],
            "Accuracy": m_acc,
            "Precision": m_prec,
            "Recall": m_rec,
            "F1-Score": m_f1,
            "ROC-AUC": m_roc,
            "PR-AUC": m_pr
        })
        
        print(f"\nModel: {res['Model']}")
        print(f"ROC-AUC: {m_roc:.4f} | PR-AUC: {m_pr:.4f} | F1: {m_f1:.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, res['pred']))

    return pd.DataFrame(metrics_list)
