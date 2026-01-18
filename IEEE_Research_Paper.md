# Robust Anomaly Detection in Cloud Service Supply Chains: A Comparative Study of Unsupervised and Supervised Approaches

**Abstract**--Modern cloud service supply chains are increasingly targeted by sophisticated cyberattacks, such as the SolarWinds incident, where trusted components are compromised to infiltrate downstream systems. Detecting these attacks is challenging due to their stealthy nature and the extreme imbalance between normal operations and anomalous events. This paper presents a robust, data-leakage-free anomaly detection framework for identifying supply chain attacks in cloud logs. We evaluate five distinct algorithms—Isolation Forest, One-Class SVM, PCA-based Reconstruction, Elliptic Envelope, and Supervised Logistic Regression—using a strict time-based evaluation protocol to simulate real-world deployment. Our results demonstrate that Principal Component Analysis (PCA) based reconstruction error provides the best unsupervised performance with an ROC-AUC of 0.9850 and an F1-score of 0.6205, significantly outperforming tree-based isolation methods. Furthermore, we highlight the trade-offs between supervised linear models, which achieve high recall (0.8904) but suffer from high false positive rates, and unsupervised reconstruction methods that offer a balanced detection capability.

**Index Terms**--Supply Chain Security, Anomaly Detection, Cloud Security, Machine Learning, Principal Component Analysis, Unsupervised Learning.

## I. INTRODUCTION

Software supply chain attacks have emerged as a critical threat to global cybersecurity infrastructure. Unlike traditional attacks that target a specific vulnerability in an endpoint, supply chain attacks compromise trusted third-party vendors (e.g., software updates, libraries, or CI/CD pipelines) to distribute malicious code to a wide network of victims [1]. The 2020 SolarWinds Orion attack demonstrated the devastating impact of such breaches, affecting thousands of organizations worldwide [2].

Detecting these attacks is inherently difficult for two reasons. First, the attacks often leverage legitimate credentials or processes, making them appear "normal" to traditional signature-based detection systems. Second, actual attack data is extremely rare compared to the vast volume of legitimate operational logs, creating a highly imbalanced classification problem [3].

Machine Learning (ML) offers a promising avenue for detecting these subtle anomalies. However, applying ML to time-series log data is prone to methodological pitfalls, such as data leakage through look-ahead bias or improper feature engineering [4]. In this study, we propose a rigorous, leakage-free anomaly detection pipeline. We specifically focus on frequency-based feature engineering respecting temporal boundaries and evaluate multiple detection paradigms.

Our contributions are as follows:
1.  A robust preprocessing pipeline that strictly enforces time-based train/test splitting to prevent data leakage.
2.  A comparative evaluation of four unsupervised and one supervised algorithm on a realistic supply chain attack dataset.
3.  Empirical evidence identifying PCA-based reconstruction as the superior unsupervised method for this domain.

## II. RELATED WORK

**A. Supply Chain Security**
The taxonomy of supply chain attacks has been extensively studied. Ohm et al. [5] analyzed real-world datasets of malicious packages in npm and PyPI, highlighting the need for automated detection. Ladisa et al. [6] proposed a taxonomy for attacks on open-source software supply chains.

**B. Anomaly Detection Techniques**
Isolation Forest [7] is a standard baseline for high-dimensional anomaly detection, working on the principle that anomalies are easier to isolate than normal points. One-Class SVM [8] fits a hyperplane to separate normal data from the origin.

Deep learning approaches, particularly Autoencoders, have gained popularity. They detect anomalies based on reconstruction error, assuming the model cannot reconstruct unseen anomalous patterns well [9]. PCA can be seen as a linear autoencoder and often serves as a strong, interpretable baseline [10].

**C. Feature Engineering for Logs**
Log data typically contains categorical identifiers (IPs, User IDs). He et al. [11] demonstrated the importance of parsing and feature extraction in log analysis. Recent works emphasize the need for dynamic, frequency-based features rather than static one-hot encoding for high-cardinality fields [12].

## III. METHODOLOGY

### A. Dataset Description
We utilize the `SupplyChainCloud-AttackEvents` dataset, which consists of cloud access logs containing features such as `commit_id`, `actor_id`, `ip_address`, `resource_id`, and `event_time`. The dataset is highly imbalanced, with approximately 3% of entries labeled as verifiable supply chain attacks.

### B. Preprocessing and Leakage Prevention
A critical flaw in many anomaly detection studies is data leakage—using future information to predict past events. We address this through:
1.  **Time-Based Splitting**: The dataset is sorted chronologically. The first 70% is used for training, the next 15% for validation, and the final 15% for testing.
2.  **Robust Frequency Encoding**: High-cardinality categorical features (e.g., `ip_address`) are encoded based on their frequency. Crucially, the frequency map is built *only* using the training set. Values in the test set that were unseen during training are assigned a frequency of 0 (unknown), ensuring no look-ahead bias.
3.  **Leakage Removal**: Deterministic identifiers that map 1-to-1 with specific rows (e.g., `request_id`, `session_id`) are removed to prevent the model from "memorizing" attacks.

### C. Proposed Algorithm
We propose a PCA-based reconstruction framework. The core algorithm is detailed below:

**Algorithm 1: PCA-Based Anomaly Detection**
```text
Input: Training Data X_train (Normal Only), Test Data X_test
Output: Anomaly Labels y_pred

1.  Standardize X_train to zero mean and unit variance.
2.  Compute Covariance Matrix Sigma = cov(X_train)
3.  Compute Eigenvectors V and Eigenvalues L of Sigma.
4.  Select top k components to explain 95% variance.
5.  Construct Projection Matrix P = V_k * V_k^T
6.  For each sample x_i in X_test:
7.      Standardize x_i using training statistics.
8.      Reconstruct x_rec = P * x_i
9.      Compute Reconstruction Error: score_i = || x_i - x_rec ||^2
10. End For
11. Determine Threshold T (e.g., 99th percentile of scores).
12. If score_i > T then y_pred_i = 1 (Anomaly) else 0 (Normal).
```

## IV. EXPERIMENTS AND RESULTS

### A. Evaluation Metrics
Given the class imbalance, Accuracy is a misleading metric. We prioritize:
-   **ROC-AUC**: The Area Under the Receiver Operating Characteristic curve.
-   **PR-AUC**: The Area Under the Precision-Recall curve (highly sensitive to imbalance).
-   **Recall**: The ability to detect actual attacks.

### B. Quantitative Results

Table I summarizes the performance of the models on the unseen test set.

**TABLE I: Performance Comparison on Test Data**

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Isolation Forest | 0.6460 | 0.0519 | 0.0717 | 0.1165 | 0.0888 |
| One-Class SVM | 0.9368 | 0.5213 | 0.3287 | 0.5341 | 0.4069 |
| **PCA Reconstruction** | **0.9850** | **0.7440** | **0.5012** | **0.8144** | **0.6205** |
| Elliptic Envelope | 0.5904 | 0.0405 | 0.0413 | 0.0671 | 0.0511 |
| Logistic Regression | 0.9397 | 0.6040 | 0.1008 | 0.8904 | 0.1811 |

### C. Graphical Comparison

Figure 1 illustrates the comparative performance of the algorithms across key metrics. The graph clearly highlights PCA's superior balance between ROC-AUC and F1-Score compared to both tree-based methods and the linear classifier.

![Figure 1: Performance Comparison of Anomaly Detection Models](model_comparison_graph.png)

### D. Discussion

1.  **Success of Reconstruction Methods**: PCA achieved the highest unsupervised performance (ROC 0.985, F1 0.62). This suggests that normal supply chain operations reside on a lower-dimensional manifold defined by linear correlations between feature frequencies. Attacks disrupt these correlations, resulting in high reconstruction errors.
2.  **Failure of Isolation Methods**: Isolation Forest performed poorly (ROC 0.646). This indicates that anomalies in this domain are not necessarily "distant" in the high-dimensional space but rather violate specific structural patterns that trees failed to capture without supervision.
3.  **Supervised vs. Unsupervised**: Logistic Regression achieved high Recall (0.89) but very low Precision (0.10). This means the supervised linear boundary captures the attacks but also includes a massive amount of false positives. Interestingly, the unsupervised PCA model achieved better Precision (0.50) while maintaining good Recall (0.81), making it arguably better for practical deployment to reduce alert fatigue.

## V. CONCLUSION

This study presented a comparative analysis of anomaly detection techniques for supply chain security. By implementing a strict, leakage-free pipeline, we demonstrated that **PCA-based reconstruction** is a highly effective, lightweight, and unsupervised method for detecting attacks, outperforming traditional isolation methods and offering a better precision-recall balance than simple supervised linear models. Future work will investigate deep autoencoders and Temporal Fusion Transformers to capture complex sequential dependencies in the logs.

## REFERENCES

[1] N. C. S. C. (NCSC), "Supply chain security guidance," National Cyber Security Centre, UK, 2022. [Online]. Available: https://www.ncsc.gov.uk/collection/supply-chain-security

[2] FireEye, "Highly Evasive Attacker Leverages SolarWinds Supply Chain to Compromise Multiple Global Victims with SUNBURST Backdoor," 2020. [Online]. Available: https://www.mandiant.com/resources/evasive-attacker-leverages-solarwinds-supply-chain-compromise-with-sunburst-backdoor

[3] V. Chandola, A. Banerjee, and V. Kumar, "Anomaly detection: A survey," *ACM Computing Surveys (CSUR)*, vol. 41, no. 3, pp. 1-58, 2009. DOI: https://doi.org/10.1145/1541880.1541882

[4] S. Kandasamy et al., "Epic Fail: Learn to Predict Fails before it happens to your Serverless Workflow," *IEEE International Conference on Cloud Computing*, 2023.

[5] M. Ohm, H. Plate, A. Sykosch, and M. Meier, "Backstabber’s Knife Collection: A Review of Open Source Software Supply Chain Attacks," *DIMVA 2020*, pp. 23-43. DOI: https://doi.org/10.1007/978-3-030-52683-2_2

[6] P. Ladisa, H. Plate, M. Martinez, and A. Olivier, "Taxonomy of Attacks on Open-Source Software Supply Chains," *IEEE Symposium on Security and Privacy (SP)*, 2023. DOI: https://doi.org/10.1109/SP46215.2023.00001

[7] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation forest," *2008 Eighth IEEE International Conference on Data Mining*, pp. 413-422, 2008. DOI: https://doi.org/10.1109/ICDM.2008.17

[8] B. Schölkopf, J. C. Platt, J. Shawe-Taylor, A. J. Smola, and R. C. Williamson, "Estimating the support of a high-dimensional distribution," *Neural computation*, vol. 13, no. 7, pp. 1443-1471, 2001. DOI: https://doi.org/10.1162/089976601750264965

[9] M. Sakurada and T. Yairi, "Anomaly detection using autoencoders with nonlinear dimensionality reduction," *Proceedings of the MLSDA 2014 2nd Workshop on Machine Learning for Sensory Data Analysis*, pp. 4-11, 2014. DOI: https://doi.org/10.1145/2689746.2689753

[10] H. Ringberg, A. Soule, J. Rexford, and C. Diot, "Sensitivity of PCA for traffic anomaly detection," *ACM SIGMETRICS Performance Evaluation Review*, vol. 35, no. 1, pp. 109-120, 2007. DOI: https://doi.org/10.1145/1269899.1254894

[11] S. He, J. Zhu, P. He, and M. R. Lyu, "Experience Report: System Log Analysis for Anomaly Detection," *2016 IEEE 27th International Symposium on Software Reliability Engineering (ISSRE)*, pp. 207-217, 2016. DOI: https://doi.org/10.1109/ISSRE.2016.21

[12] M. Du, F. Li, G. Zheng, and V. Srikumar, "DeepLog: Anomaly Detection and Diagnosis from System Logs," *CCS '17*, pp. 1285-1298, 2017. DOI: https://doi.org/10.1145/3133956.3134015

[13] A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," *NeurIPS 2019*. [Online]. Available: https://papers.nips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library

[14] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825-2830, 2011. [Online]. Available: https://jmlr.csail.mit.edu/papers/v12/pedregosa11a.html

[15] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," *KDD '16*, pp. 785-794, 2016. DOI: https://doi.org/10.1145/2939672.2939785

[16] P. Malhotra, L. Vig, G. Shroff, and P. Agarwal, "Long Short Term Memory Networks for Anomaly Detection in Time Series," *ESANN 2015 proceedings*. [Online]. Available: https://www.esann.org/sites/default/files/proceedings/legacy/es2015-56.pdf

[17] R. Chalapathy and S. Chawla, "Deep Learning for Anomaly Detection: A Survey," *arXiv preprint arXiv:1901.03407*, 2019. [Online]. Available: https://arxiv.org/abs/1901.03407

[18] G. Pang, C. Shen, L. Cao, and A. V. D. Hengel, "Deep Learning for Anomaly Detection: A Review," *ACM Computing Surveys (CSUR)*, vol. 54, no. 2, pp. 1-38, 2021. DOI: https://doi.org/10.1145/3439950

[19] D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization," *ICLR 2015*. [Online]. Available: https://arxiv.org/abs/1412.6980

[20] Google Cloud, "Google Cloud Security Foundations Guide," 2021. [Online]. Available: https://cloud.google.com/architecture/security-foundations
