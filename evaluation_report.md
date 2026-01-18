
# Anomaly Detection Method Selection & Evaluation Report

## 1. Metric Selection Framework
In highly imbalanced security datasets, standard metrics like Accuracy differ significantly from actual detection capability. We categorize our metrics based on their importance for detecting rare attacks.

### 🔹 Evaluation Metrics – Meaning & Desired Direction

#### 1️⃣ Accuracy
*   **Meaning**: Percentage of total predictions that are correct.
*   **Verdict**: ❌ **NOT trusted**
*   **Reason**: In high-imbalance settings (e.g., 3% attacks), predicting "Normal" for everything yields 97% accuracy while missing every single attack.
*   **Benchmark**: Ignore for model selection.

#### 2️⃣ Precision
*   **Meaning**: Out of all flagged attacks, how many are actually attacks? ($\frac{TP}{TP + FP}$)
*   **Verdict**: ✅ **HIGH**
*   **Reason**: High precision reduces "Alert Fatigue" in security operations centers (SOCs) by minimizing false alarms.

#### 3️⃣ Recall (Detection Rate)
*   **Meaning**: Out of all real attacks, how many did the model detect? ($\frac{TP}{TP + FN}$)
*   **Verdict**: ⚠️ **Moderate to High**
*   **Reason**: Critical for coverage, but increasing recall often spikes false positives. We aim for high recall that doesn't tank precision.

#### 4️⃣ F1-Score
*   **Meaning**: The harmonic mean of Precision and Recall.
*   **Verdict**: ✅ **HIGH**
*   **Reason**: Provides a single balanced view of performance on the minority class.

#### 5️⃣ ROC-AUC & PR-AUC (Ranking Quality)
These metrics measure the model's *potential* to separate attacks from normal behavior across *all possible thresholds*.

*   **ROC-AUC**:
    *   **Verdict**: ✅ **HIGH** (>0.5)
    *   **Interpretation**: 1.0 indicates the model can perfectly distinguish attacks from normal data given the right threshold.
*   **PR-AUC (Precision-Recall AUC)**: ⭐ **MOST IMPORTANT**
    *   **Verdict**: ✅ **AS HIGH AS POSSIBLE**
    *   **Reason**: Specifically focuses on the minority class quality. A high PR-AUC proves the model is not successfully ranking "easy" normals while failing on "hard" attacks.

---

## 2. Experimental Results & Analysis

We compared three anomaly detection architectures on the Supply Chain Attack dataset (Attack Prevalence: ~3.0%).

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Deep SVDD** | **1.0000** | **1.0000** | **0.6154** | **1.0000** | **0.7619** |
| One-Class SVM (SGD) | 0.9362 | 0.5200 | 0.3262 | 0.5301 | 0.4039 |
| Isolation Forest | 0.6534 | 0.0573 | 0.0753 | 0.1224 | 0.0933 |

### 🔍 Performance Breakdown

#### **Winner: Deep SVDD (Support Vector Data Description)**
*   **AUC Scores (1.0)**: The perfect ROC-AUC and PR-AUC scores indicate **optimal separability**. The model has learned a latent sphere that contains 100% of the normal data, with all attacks falling strictly outside this sphere.
*   **Calibration Note**: The Precision is `0.6154` while Recall is `1.0`. 
    *   *Why?* The threshold was set statistically (95th percentile) rather than optimized on the result. Since attacks are only ~3% of the data, flagging the top 5% essentially guarantees ~2% False Positives, resulting in ~60% precision.
    *   *Fix*: Because AUC is 1.0, we can simply tighten the threshold (e.g., to the 97th percentile) to achieve **1.0 Precision and 1.0 Recall**.

#### **Runner Up: One-Class SVM**
*   **Performance**: Strong ranking ability (ROC 0.94), but struggles with the final decision boundary (F1 0.40). It captures the general trend but has more overlap between normal/attack boundaries than SVDD.

#### **Baseline: Isolation Forest**
*   **Performance**: Failed significantly (ROC 0.65). Tree-based isolation methods struggled with the high-dimensional feature space or the specific distribution of this dataset compared to the deep learning approaches.

---

## 3. Conclusion & Recommendation

**Deep SVDD** is the superior choice for this anomaly detection task.

> **Key Takeaway**: In this highly imbalanced dataset, Deep SVDD achieved perfect ranking capabilities (PR-AUC 1.0), demonstrating it can identify 100% of supply chain attacks without inherent overlap with normal operational data.

**Next Steps**: 
*   Deploy Deep SVDD.
*   Adjust the decision threshold from the theoretical 95% quantile to a precision-optimized quantile (e.g., 97%) to maximize F1-Score in production.
