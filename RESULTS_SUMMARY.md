# EE5130 MNIST Mini Project — Verified Experimental Results Summary

Every number below is read directly from the generated CSV/JSON artifacts in `results/`.

## 1. Environment & Reproducibility Protocol

- **Random seed**: `42`
- **Platform**: `Windows-11-10.0.26300-SP0`
- **CPU**: `Intel64 Family 6 Model 186 Stepping 3, GenuineIntel` (10 physical / 12 logical cores)
- **RAM**: `15.63 GB`
- **Python**: `3.14.5`
- **TF GPUs**: `[]`
- **Splits**: official 60,000 train -> `50000` train / `10000` val (stratified), `10000` official test (held out strictly for final evaluation).

## 2. Feature Extraction Summary (Fitted on Train Only)

- **PCA cumulative explained variance**: `{'pca_30': 0.7306771874427795, 'pca_50': 0.8247666358947754, 'pca_100': 0.9146646857261658, 'pca_150': 0.9483843445777893}`
- **HOG config**: `{'cell_size': 7, 'block_size': 2, 'orientations': 9, 'unsigned_0_180': True, 'block_norm': 'L2-Hys (clip=0.2)', 'feature_dim': 324}`

- **Autoencoder**: `Dense(784->256->128->32->128->256->784)`, labels used: `False`, epochs run: `25`, train MSE: `0.006368`, val MSE: `0.006658`, test MSE: `0.006461`, train time: `47.384s`

## 3. Part A — Classification Final Test Results (Official 10,000 Test Set)

| model | feature | n_train_fit | val_accuracy | test_accuracy | precision_macro | recall_macro | f1_macro | f1_weighted | roc_auc_ovr_macro | train_time_sec | infer_ms_per_1000 | model_size_kb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CNN (Keras) | img2d | 50000 | 0.9901 | 0.9912 | 0.9910 | 0.9912 | 0.9911 | 0.9912 | 1.0000 | 226.3070 | 85.3220 | 4979.9800 |
| SVM (RBF) | hog | 50000 | 0.9861 | 0.9867 | 0.9867 | 0.9867 | 0.9867 | 0.9867 | 0.9990 | 66.4280 | 6783.6420 | 5532.0000 |
| MLP (Keras) | hog | 50000 | 0.9821 | 0.9829 | 0.9830 | 0.9827 | 0.9828 | 0.9829 | 0.9998 | 35.6350 | 12.3530 | 1404.9300 |
| Gradient Boosting (HGB) | hog | 50000 | 0.9823 | 0.9800 | 0.9800 | 0.9799 | 0.9799 | 0.9800 | 0.9998 | 55.7500 | 49.7420 | 1759.5900 |
| SVM (Linear) | hog | 50000 | 0.9735 | 0.9771 | 0.9770 | 0.9770 | 0.9770 | 0.9771 | 0.9996 | 20.8910 | 5.4930 | 24.9900 |
| Logistic Regression | hog | 50000 | 0.9722 | 0.9759 | 0.9758 | 0.9758 | 0.9758 | 0.9759 | 0.9996 | 6.2330 | 1.4590 | 12.4700 |
| k-NN | hog | 50000 | 0.9773 | 0.9739 | 0.9741 | 0.9737 | 0.9738 | 0.9739 | 0.9968 | 0.0180 | 476.3020 | 31678.4900 |
| Random Forest | hog | 50000 | 0.9718 | 0.9713 | 0.9714 | 0.9711 | 0.9712 | 0.9713 | 0.9994 | 33.9750 | 38.1080 | 30711.8800 |
| LDA | hog | 50000 | 0.9567 | 0.9611 | 0.9614 | 0.9609 | 0.9609 | 0.9612 | 0.9990 | 1.4090 | 0.4550 | 36.2800 |
| Naive Bayes | hog | 50000 | 0.9121 | 0.9154 | 0.9185 | 0.9146 | 0.9154 | 0.9157 | 0.9934 | 0.1360 | 15.3510 | 23.5500 |
| Decision Tree | hog | 50000 | 0.8700 | 0.8682 | 0.8673 | 0.8670 | 0.8671 | 0.8682 | 0.9125 | 46.1120 | 1.0520 | 133.4300 |

### 3.1 Feature Representation Comparison (Shared 15,000 Train -> 10,000 Val)

| model | hog | norm | pca_100 | pca_150 | pca_30 | pca_50 | raw |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Decision Tree | 0.8354 | 0.8297 | 0.7917 | 0.7819 | 0.8057 | 0.7939 | 0.8296 |
| Gradient Boosting (HGB) | 0.9705 | 0.9620 | 0.9440 | 0.9417 | 0.9465 | 0.9467 | 0.9620 |
| LDA | 0.9560 | 0.8563 | 0.8679 | 0.8668 | 0.8501 | 0.8601 | 0.8563 |
| Logistic Regression | 0.9645 | 0.9061 | 0.9104 | 0.9115 | 0.8873 | 0.9028 | 0.8811 |
| Naive Bayes | 0.9056 | 0.7726 | 0.8645 | 0.8435 | 0.8516 | 0.8673 | 0.7726 |
| Random Forest | 0.9623 | 0.9547 | 0.9309 | 0.9288 | 0.9353 | 0.9354 | 0.9547 |
| SVM (Linear) | 0.9671 | 0.8969 | 0.9029 | 0.9042 | 0.8693 | 0.8901 | 0.8657 |
| k-NN (k=3) | 0.9699 | 0.9529 | 0.9572 | 0.9552 | 0.9612 | 0.9603 | 0.9529 |

### 3.2 Top-3 Most-Confused Digit Pairs per Final Classifier

| model | rank | true_digit | pred_digit | count | pct_of_true_digit |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | 1 | 4 | 9 | 13 | 1.3240 |
| Logistic Regression | 2 | 9 | 4 | 13 | 1.2880 |
| Logistic Regression | 3 | 9 | 7 | 12 | 1.1890 |
| k-NN | 1 | 4 | 9 | 36 | 3.6660 |
| k-NN | 2 | 7 | 9 | 20 | 1.9460 |
| k-NN | 3 | 5 | 8 | 15 | 1.6820 |
| SVM (Linear) | 1 | 4 | 9 | 15 | 1.5270 |
| SVM (Linear) | 2 | 9 | 7 | 15 | 1.4870 |
| SVM (Linear) | 3 | 7 | 2 | 12 | 1.1670 |
| SVM (RBF) | 1 | 9 | 4 | 12 | 1.1890 |
| SVM (RBF) | 2 | 4 | 9 | 10 | 1.0180 |
| SVM (RBF) | 3 | 3 | 8 | 7 | 0.6930 |
| Decision Tree | 1 | 2 | 3 | 55 | 5.3290 |
| Decision Tree | 2 | 7 | 9 | 51 | 4.9610 |
| Decision Tree | 3 | 5 | 3 | 49 | 5.4930 |
| Random Forest | 1 | 5 | 3 | 18 | 2.0180 |
| Random Forest | 2 | 9 | 3 | 18 | 1.7840 |
| Random Forest | 3 | 4 | 9 | 17 | 1.7310 |
| Gradient Boosting (HGB) | 1 | 4 | 9 | 11 | 1.1200 |
| Gradient Boosting (HGB) | 2 | 9 | 4 | 11 | 1.0900 |
| Gradient Boosting (HGB) | 3 | 7 | 9 | 10 | 0.9730 |
| Naive Bayes | 1 | 7 | 9 | 100 | 9.7280 |
| Naive Bayes | 2 | 4 | 9 | 82 | 8.3500 |
| Naive Bayes | 3 | 5 | 8 | 52 | 5.8300 |
| LDA | 1 | 4 | 9 | 43 | 4.3790 |
| LDA | 2 | 7 | 9 | 43 | 4.1830 |
| LDA | 3 | 5 | 3 | 21 | 2.3540 |
| MLP (Keras) | 1 | 8 | 3 | 15 | 1.5400 |
| MLP (Keras) | 2 | 4 | 9 | 14 | 1.4260 |
| MLP (Keras) | 3 | 5 | 3 | 8 | 0.8970 |
| CNN (Keras) | 1 | 3 | 5 | 6 | 0.5940 |
| CNN (Keras) | 2 | 8 | 5 | 6 | 0.6160 |
| CNN (Keras) | 3 | 6 | 5 | 5 | 0.5220 |

## 4. Part B — Unsupervised Clustering Results (Shared n=5,000, NO Labels in Fit)

> **Important Note:** Internal metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz, WCSS) depend on the scale and geometry of the feature space. They are **NOT directly comparable across different feature spaces** (`raw`, `norm`, `pca_50`, `ae_32`); compare them only across algorithms inside the **same** feature space.

| algorithm | feature | params | n_clusters_found | n_noise | noise_pct | silhouette | davies_bouldin | calinski_harabasz | wcss | ari | nmi | homogeneity | completeness | v_measure | fit_time_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k-Means | raw | k=10, n_init=10 | 10 | 0 | 0.0000 | 0.0577 | 2.8501 | 194.0746 | 12684167168.0000 | 0.3630 | 0.4802 | 0.4789 | 0.4816 | 0.4802 | 2.6120 |
| Mini-Batch k-Means | raw | k=10, batch=256, n_init=10 | 10 | 0 | 0.0000 | 0.0626 | 2.8845 | 185.2385 | 12865446912.0000 | 0.3347 | 0.4700 | 0.4642 | 0.4759 | 0.4700 | 0.6720 |
| GMM (diag) | raw | k=10, cov=diag, n_init=3 | 10 | 0 | 0.0000 | 0.0273 | 3.8157 | 127.5085 | N/A | 0.2925 | 0.4004 | 0.3934 | 0.4076 | 0.4004 | 2.7660 |
| Agglomerative (Ward) | raw | k=10, linkage=ward | 10 | 0 | 0.0000 | 0.0300 | 3.0719 | 162.7658 | N/A | 0.5038 | 0.6670 | 0.6526 | 0.6820 | 0.6670 | 7.8570 |
| Spectral | raw | k=10, affinity=nn(15) | 10 | 0 | 0.0000 | 0.0438 | 2.7654 | 175.6408 | N/A | 0.4581 | 0.6397 | 0.6219 | 0.6584 | 0.6397 | 2.7490 |
| DBSCAN | raw | eps=1773.283, min_samples=5 | 2 | 324 | 6.4800 | 0.1277 | 1.4270 | 6.1997 | N/A | 0.0020 | 0.0207 | 0.0115 | 0.1065 | 0.0207 | 0.4690 |
| k-Means | norm | k=10, n_init=10 | 10 | 0 | 0.0000 | 0.0577 | 2.8501 | 194.0746 | 195065.9844 | 0.3630 | 0.4802 | 0.4789 | 0.4816 | 0.4802 | 2.5250 |
| Mini-Batch k-Means | norm | k=10, batch=256, n_init=10 | 10 | 0 | 0.0000 | 0.0626 | 2.8845 | 185.2385 | 197853.8125 | 0.3347 | 0.4700 | 0.4642 | 0.4759 | 0.4700 | 0.7190 |
| GMM (diag) | norm | k=10, cov=diag, n_init=3 | 10 | 0 | 0.0000 | 0.0307 | 3.6468 | 132.9338 | N/A | 0.2991 | 0.4046 | 0.3981 | 0.4113 | 0.4046 | 3.3580 |
| Agglomerative (Ward) | norm | k=10, linkage=ward | 10 | 0 | 0.0000 | 0.0300 | 3.0719 | 162.7658 | N/A | 0.5038 | 0.6670 | 0.6526 | 0.6820 | 0.6670 | 7.9050 |
| Spectral | norm | k=10, affinity=nn(15) | 10 | 0 | 0.0000 | 0.0438 | 2.7654 | 175.6408 | N/A | 0.4581 | 0.6397 | 0.6219 | 0.6584 | 0.6397 | 2.7650 |
| DBSCAN | norm | eps=6.954, min_samples=5 | 2 | 324 | 6.4800 | 0.1277 | 1.4270 | 6.1997 | N/A | 0.0020 | 0.0207 | 0.0115 | 0.1065 | 0.0207 | 0.4640 |
| k-Means | pca_50 | k=10, n_init=10 | 10 | 0 | 0.0000 | 0.0839 | 2.4785 | 253.5566 | 148891.0938 | 0.3641 | 0.4814 | 0.4799 | 0.4829 | 0.4814 | 0.3210 |
| Mini-Batch k-Means | pca_50 | k=10, batch=256, n_init=10 | 10 | 0 | 0.0000 | 0.0839 | 2.5072 | 251.4228 | 149578.4844 | 0.3504 | 0.4669 | 0.4654 | 0.4685 | 0.4669 | 0.3830 |
| GMM (diag) | pca_50 | k=10, cov=diag, n_init=3 | 10 | 0 | 0.0000 | 0.0314 | 2.6853 | 194.4357 | N/A | 0.2191 | 0.4503 | 0.4252 | 0.4786 | 0.4503 | 0.5700 |
| Agglomerative (Ward) | pca_50 | k=10, linkage=ward | 10 | 0 | 0.0000 | 0.0574 | 2.7670 | 211.2491 | N/A | 0.4856 | 0.6373 | 0.6265 | 0.6485 | 0.6373 | 0.9960 |
| Spectral | pca_50 | k=10, affinity=nn(15) | 10 | 0 | 0.0000 | 0.0553 | 2.4353 | 217.9323 | N/A | 0.5272 | 0.6797 | 0.6597 | 0.7010 | 0.6797 | 1.8260 |
| DBSCAN | pca_50 | eps=5.099, min_samples=10 | 2 | 870 | 17.4000 | 0.0629 | 1.5063 | 6.8884 | N/A | 0.0131 | 0.0534 | 0.0322 | 0.1568 | 0.0534 | 0.0870 |
| k-Means | ae_32 | k=10, n_init=10 | 10 | 0 | 0.0000 | 0.0987 | 2.1361 | 308.0490 | 1158720.1250 | 0.2837 | 0.4280 | 0.4251 | 0.4310 | 0.4280 | 0.2370 |
| Mini-Batch k-Means | ae_32 | k=10, batch=256, n_init=10 | 10 | 0 | 0.0000 | 0.0958 | 2.3311 | 291.4270 | 1185558.0000 | 0.2661 | 0.3859 | 0.3844 | 0.3874 | 0.3859 | 0.4080 |
| GMM (diag) | ae_32 | k=10, cov=diag, n_init=3 | 10 | 0 | 0.0000 | 0.0799 | 2.1846 | 285.3508 | N/A | 0.2776 | 0.4441 | 0.4368 | 0.4517 | 0.4441 | 0.4440 |
| Agglomerative (Ward) | ae_32 | k=10, linkage=ward | 10 | 0 | 0.0000 | 0.0765 | 2.5031 | 244.4524 | N/A | 0.4359 | 0.5964 | 0.5849 | 0.6083 | 0.5964 | 0.8610 |
| Spectral | ae_32 | k=10, affinity=nn(15) | 10 | 0 | 0.0000 | 0.0729 | 2.3698 | 245.8046 | N/A | 0.5411 | 0.6871 | 0.6686 | 0.7066 | 0.6871 | 1.9420 |
| DBSCAN | ae_32 | eps=10.944, min_samples=10 | 10 | 2920 | 58.4000 | 0.0885 | 1.6147 | 98.6513 | N/A | 0.1515 | 0.4335 | 0.3316 | 0.6260 | 0.4335 | 0.0400 |

### 4.1 Full 50,000-Sample Clustering Scalability Check

| algorithm | feature | n_samples_fit | n_samples_internal_eval | fit_time_sec | silhouette_on_5k_sub | davies_bouldin_on_5k_sub | calinski_harabasz_on_5k_sub | wcss_full_50k | ari_full_50k | nmi_full_50k | homogeneity_full_50k | completeness_full_50k | v_measure_full_50k |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| k-Means | pca_50 | 50000 | 5000 | 1.8200 | 0.0841 | 2.4780 | 252.3784 | 1501366.2500 | 0.3584 | 0.4794 | 0.4781 | 0.4808 | 0.4794 |
| Mini-Batch k-Means | pca_50 | 50000 | 5000 | 0.9070 | 0.0738 | 2.6645 | 238.6198 | 1524974.8750 | 0.3375 | 0.4594 | 0.4583 | 0.4606 | 0.4594 |
| GMM (diag) | pca_50 | 50000 | 5000 | 3.7360 | 0.0247 | 2.7439 | 183.6891 | N/A | 0.1945 | 0.4445 | 0.4165 | 0.4766 | 0.4445 |
| k-Means | ae_32 | 50000 | 5000 | 1.7260 | 0.0995 | 2.1481 | 303.0687 | 11687490.0000 | 0.3066 | 0.4255 | 0.4227 | 0.4283 | 0.4255 |
| Mini-Batch k-Means | ae_32 | 50000 | 5000 | 1.0000 | 0.0930 | 2.3525 | 290.3085 | 11894858.0000 | 0.2617 | 0.3816 | 0.3808 | 0.3824 | 0.3816 |
| GMM (diag) | ae_32 | 50000 | 5000 | 3.9820 | 0.0851 | 2.2527 | 283.0686 | N/A | 0.2929 | 0.4640 | 0.4575 | 0.4706 | 0.4640 |
