"""Unsupervised clustering experiments for EE5130 MNIST Mini Project.

STRICT UNSUPERVISED PROTOCOL:
  - Digit labels are NEVER passed to any clustering algorithm, PCA, autoencoder,
    or parameter selector (e.g., k-distance curve, BIC/AIC, silhouette).
  - External metrics (ARI, NMI, homogeneity, completeness, V-measure) and digit
    distributions are computed strictly AFTER clustering completes.
  - All 6 algorithms x 4 feature spaces share the exact same documented stratified
    5,000-sample subset from X_train.
  - Internal metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz, WCSS) are
    NOT directly comparable across different feature spaces; compare them only
    across algorithms operating inside the same feature space.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import (
    DBSCAN,
    AgglomerativeClustering,
    KMeans,
    MiniBatchKMeans,
    SpectralClustering,
)
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    completeness_score,
    davies_bouldin_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from .config import (
    CLU_MODELS_DIR,
    CLU_PCA_SWEEP_LIST,
    DATA_DIR,
    RESULTS_DIR,
    SEED,
    save_json,
)
from .data_utils import MNISTData
from .features import FeatureStore


# ---------------------------------------------------------------------------
# Metrics helper
# ---------------------------------------------------------------------------
def _safe_internal_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Compute Silhouette, Davies-Bouldin, Calinski-Harabasz safely."""
    unique = np.unique(labels)
    if len(unique) < 2 or len(unique) >= len(labels):
        return {
            "silhouette": float("nan"),
            "davies_bouldin": float("nan"),
            "calinski_harabasz": float("nan"),
        }
    try:
        sil = float(silhouette_score(X, labels, metric="euclidean"))
    except Exception:
        sil = float("nan")
    try:
        db = float(davies_bouldin_score(X, labels))
    except Exception:
        db = float("nan")
    try:
        ch = float(calinski_harabasz_score(X, labels))
    except Exception:
        ch = float("nan")
    return {
        "silhouette": sil,
        "davies_bouldin": db,
        "calinski_harabasz": ch,
    }


def _evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    y_true: np.ndarray,
    wcss: Optional[float] = None,
    has_noise_label: bool = False,
) -> Dict[str, Any]:
    """Compute internal (no labels) and external (post-hoc) metrics."""
    n_total = len(labels)
    if has_noise_label:
        noise_mask = labels == -1
        n_noise = int(noise_mask.sum())
        non_noise_mask = ~noise_mask
        n_clusters = int(len(np.unique(labels[non_noise_mask])))
        # Internal metrics excluding noise (standard for DBSCAN)
        if non_noise_mask.sum() >= 2 and n_clusters >= 2:
            intl = _safe_internal_metrics(X[non_noise_mask], labels[non_noise_mask])
            ari_non_noise = float(adjusted_rand_score(y_true[non_noise_mask], labels[non_noise_mask]))
            nmi_non_noise = float(normalized_mutual_info_score(y_true[non_noise_mask], labels[non_noise_mask]))
        else:
            intl = {"silhouette": float("nan"), "davies_bouldin": float("nan"), "calinski_harabasz": float("nan")}
            ari_non_noise = float("nan")
            nmi_non_noise = float("nan")
    else:
        n_noise = 0
        n_clusters = int(len(np.unique(labels)))
        intl = _safe_internal_metrics(X, labels)
        ari_non_noise = float("nan")
        nmi_non_noise = float("nan")

    # External metrics across ALL points (noise counted as cluster -1 if present)
    ari = float(adjusted_rand_score(y_true, labels))
    nmi = float(normalized_mutual_info_score(y_true, labels))
    hom = float(homogeneity_score(y_true, labels))
    comp = float(completeness_score(y_true, labels))
    vm = float(v_measure_score(y_true, labels))

    return {
        "n_clusters_found": n_clusters,
        "n_noise": n_noise,
        "noise_pct": round(100.0 * n_noise / max(n_total, 1), 3),
        "silhouette": round(intl["silhouette"], 6) if not np.isnan(intl["silhouette"]) else float("nan"),
        "davies_bouldin": round(intl["davies_bouldin"], 6) if not np.isnan(intl["davies_bouldin"]) else float("nan"),
        "calinski_harabasz": round(intl["calinski_harabasz"], 4) if not np.isnan(intl["calinski_harabasz"]) else float("nan"),
        "wcss": round(float(wcss), 4) if wcss is not None else float("nan"),
        "ari": round(ari, 6),
        "nmi": round(nmi, 6),
        "homogeneity": round(hom, 6),
        "completeness": round(comp, 6),
        "v_measure": round(vm, 6),
        "ari_excluding_noise": round(ari_non_noise, 6) if not np.isnan(ari_non_noise) else float("nan"),
        "nmi_excluding_noise": round(nmi_non_noise, 6) if not np.isnan(nmi_non_noise) else float("nan"),
    }


def _find_representative_indices(X: np.ndarray, labels: np.ndarray, n_per_cluster: int = 5) -> Dict[str, List[int]]:
    """Return subset-local indices of samples closest to each cluster centroid/mean."""
    reps: Dict[str, List[int]] = {}
    for cid in sorted(np.unique(labels)):
        if cid == -1:
            continue
        mask = np.where(labels == cid)[0]
        if len(mask) == 0:
            continue
        centroid = X[mask].mean(axis=0, keepdims=True)
        dists = np.linalg.norm(X[mask] - centroid, axis=1)
        order = np.argsort(dists)[:n_per_cluster]
        reps[str(int(cid))] = [int(mask[i]) for i in order]
    return reps


def _pick_dbscan_eps_grid(X: np.ndarray, k: int = 10) -> Tuple[np.ndarray, List[float]]:
    """Compute sorted k-distance curve (purely unsupervised) and quantile-based eps grid."""
    nn = NearestNeighbors(n_neighbors=k, n_jobs=-1)
    nn.fit(X)
    dists, _ = nn.kneighbors(X)
    k_dists = np.sort(dists[:, -1])
    # Select representative eps values around the upper knee / mid-to-high quantiles
    quantiles = [0.25, 0.45, 0.60, 0.75, 0.85, 0.92]
    eps_vals = sorted(list({round(float(np.quantile(k_dists, q)), 3) for q in quantiles}))
    # Ensure strictly positive and sensible separation
    eps_vals = [e for e in eps_vals if e > 0]
    return k_dists.astype(np.float32), eps_vals


def _compute_2d_embeddings(X: np.ndarray, label: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 2D PCA, t-SNE, and UMAP embeddings (strictly unsupervised)."""
    print(f"  [2D Embeddings] Computing PCA / t-SNE / UMAP on {label} (shape={X.shape})...")
    emb_pca = PCA(n_components=2, random_state=SEED).fit_transform(X).astype(np.float32)

    tsne = TSNE(n_components=2, perplexity=30, learning_rate="auto", init="pca", random_state=SEED, max_iter=1000)
    emb_tsne = tsne.fit_transform(X).astype(np.float32)

    import umap
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=SEED)
    emb_umap = reducer.fit_transform(X).astype(np.float32)
    return emb_pca, emb_tsne, emb_umap


# ---------------------------------------------------------------------------
# Main clustering suite
# ---------------------------------------------------------------------------
def run_clustering_experiments(
    data: MNISTData,
    features: FeatureStore,
    ae_latents: Dict[str, np.ndarray],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sub = data.clu_main_sub_idx
    y_sub = data.y_train[sub]

    feat_map: Dict[str, np.ndarray] = {
        "raw": features.train["raw"][sub],
        "norm": features.train["norm"][sub],
        "pca_50": features.train["pca_50"][sub],
        "ae_32": ae_latents["train_latent"][sub],
    }

    print(f"\n=== CLUSTERING EXPERIMENTS (SHARED SUBSET n={len(sub)}, STRICTLY NO LABELS IN FIT) ===")

    # -----------------------------------------------------------------------
    # 1. Core 6 algorithms x 4 feature spaces comparison (k=10 for partitioned;
    #    data-driven best eps for DBSCAN)
    # -----------------------------------------------------------------------
    main_rows: List[Dict[str, Any]] = []
    dbscan_sweep_rows: List[Dict[str, Any]] = []
    kdist_curves: Dict[str, np.ndarray] = {}
    stored_labels: Dict[str, np.ndarray] = {}
    stored_models_info: Dict[str, str] = {}

    for feat_name, X in feat_map.items():
        print(f"\n  --- Feature space: {feat_name} (shape={X.shape}) ---")

        # k-Means (k=10)
        t0 = time.perf_counter()
        km = KMeans(n_clusters=10, init="k-means++", n_init=10, max_iter=300, random_state=SEED)
        lbl_km = km.fit_predict(X)
        fit_km = time.perf_counter() - t0
        m_km = _evaluate_clustering(X, lbl_km, y_sub, wcss=float(km.inertia_))
        main_rows.append({"algorithm": "k-Means", "feature": feat_name, "feature_dim": X.shape[1], "n_samples": len(X), "params": "k=10, n_init=10", "fit_time_sec": round(fit_km, 3), **m_km})
        stored_labels[f"kmeans__{feat_name}"] = lbl_km.astype(np.int32)
        joblib.dump(km, CLU_MODELS_DIR / f"kmeans_{feat_name}_k10.joblib", compress=3)
        print(f"    k-Means          | sil={m_km['silhouette']:.4f} | db={m_km['davies_bouldin']:.3f} | ARI={m_km['ari']:.4f} | NMI={m_km['nmi']:.4f} ({fit_km:.2f}s)")

        # Mini-Batch k-Means (k=10)
        t0 = time.perf_counter()
        mb = MiniBatchKMeans(n_clusters=10, init="k-means++", batch_size=256, n_init=10, random_state=SEED)
        lbl_mb = mb.fit_predict(X)
        fit_mb = time.perf_counter() - t0
        m_mb = _evaluate_clustering(X, lbl_mb, y_sub, wcss=float(mb.inertia_))
        main_rows.append({"algorithm": "Mini-Batch k-Means", "feature": feat_name, "feature_dim": X.shape[1], "n_samples": len(X), "params": "k=10, batch=256, n_init=10", "fit_time_sec": round(fit_mb, 3), **m_mb})
        stored_labels[f"minibatch_kmeans__{feat_name}"] = lbl_mb.astype(np.int32)
        joblib.dump(mb, CLU_MODELS_DIR / f"minibatch_kmeans_{feat_name}_k10.joblib", compress=3)
        print(f"    MiniBatch k-M    | sil={m_mb['silhouette']:.4f} | db={m_mb['davies_bouldin']:.3f} | ARI={m_mb['ari']:.4f} | NMI={m_mb['nmi']:.4f} ({fit_mb:.2f}s)")

        # GMM (k=10, diag covariance for numerical stability across high-dim raw/norm and apples-to-apples comparison)
        t0 = time.perf_counter()
        gmm = GaussianMixture(n_components=10, covariance_type="diag", n_init=3, reg_covar=1e-4 if feat_name != "raw" else 1.0, random_state=SEED)
        lbl_gmm = gmm.fit_predict(X)
        fit_gmm = time.perf_counter() - t0
        m_gmm = _evaluate_clustering(X, lbl_gmm, y_sub, wcss=None)
        main_rows.append({"algorithm": "GMM (diag)", "feature": feat_name, "feature_dim": X.shape[1], "n_samples": len(X), "params": "k=10, cov=diag, n_init=3", "fit_time_sec": round(fit_gmm, 3), **m_gmm})
        stored_labels[f"gmm__{feat_name}"] = lbl_gmm.astype(np.int32)
        joblib.dump(gmm, CLU_MODELS_DIR / f"gmm_diag_{feat_name}_k10.joblib", compress=3)
        print(f"    GMM (diag)       | sil={m_gmm['silhouette']:.4f} | db={m_gmm['davies_bouldin']:.3f} | ARI={m_gmm['ari']:.4f} | NMI={m_gmm['nmi']:.4f} ({fit_gmm:.2f}s)")

        # Agglomerative (Ward linkage, k=10)
        t0 = time.perf_counter()
        agg = AgglomerativeClustering(n_clusters=10, linkage="ward")
        lbl_agg = agg.fit_predict(X)
        fit_agg = time.perf_counter() - t0
        m_agg = _evaluate_clustering(X, lbl_agg, y_sub, wcss=None)
        main_rows.append({"algorithm": "Agglomerative (Ward)", "feature": feat_name, "feature_dim": X.shape[1], "n_samples": len(X), "params": "k=10, linkage=ward", "fit_time_sec": round(fit_agg, 3), **m_agg})
        stored_labels[f"agglomerative__{feat_name}"] = lbl_agg.astype(np.int32)
        joblib.dump(agg, CLU_MODELS_DIR / f"agglomerative_ward_{feat_name}_k10.joblib", compress=3)
        print(f"    Agglomerative    | sil={m_agg['silhouette']:.4f} | db={m_agg['davies_bouldin']:.3f} | ARI={m_agg['ari']:.4f} | NMI={m_agg['nmi']:.4f} ({fit_agg:.2f}s)")

        # Spectral Clustering (nearest_neighbors affinity, k=10)
        try:
            t0 = time.perf_counter()
            spec = SpectralClustering(n_clusters=10, affinity="nearest_neighbors", n_neighbors=15, assign_labels="kmeans", random_state=SEED, n_jobs=-1)
            lbl_spec = spec.fit_predict(X)
            fit_spec = time.perf_counter() - t0
            m_spec = _evaluate_clustering(X, lbl_spec, y_sub, wcss=None)
            main_rows.append({"algorithm": "Spectral", "feature": feat_name, "feature_dim": X.shape[1], "n_samples": len(X), "params": "k=10, affinity=nn(15)", "fit_time_sec": round(fit_spec, 3), **m_spec})
            stored_labels[f"spectral__{feat_name}"] = lbl_spec.astype(np.int32)
            joblib.dump(spec, CLU_MODELS_DIR / f"spectral_{feat_name}_k10.joblib", compress=3)
            print(f"    Spectral (nn=15) | sil={m_spec['silhouette']:.4f} | db={m_spec['davies_bouldin']:.3f} | ARI={m_spec['ari']:.4f} | NMI={m_spec['nmi']:.4f} ({fit_spec:.2f}s)")
        except Exception as e:
            print(f"    Spectral FAILED on {feat_name}: {e}")
            main_rows.append({"algorithm": "Spectral", "feature": feat_name, "feature_dim": X.shape[1], "n_samples": len(X), "params": "k=10, affinity=nn(15)", "fit_time_sec": float("nan"), "error": str(e)})

        # DBSCAN: k-distance sweep (unsupervised, NO forced k=10!)
        k_dists, eps_grid = _pick_dbscan_eps_grid(X, k=10)
        kdist_curves[feat_name] = k_dists
        best_db_row = None
        best_db_labels = None
        best_db_obj = None
        for min_samples in [5, 10]:
            for eps in eps_grid:
                t0 = time.perf_counter()
                db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
                lbl_db = db.fit_predict(X)
                fit_db = time.perf_counter() - t0
                m_db = _evaluate_clustering(X, lbl_db, y_sub, wcss=None, has_noise_label=True)
                row_db = {
                    "algorithm": "DBSCAN",
                    "feature": feat_name,
                    "feature_dim": X.shape[1],
                    "n_samples": len(X),
                    "eps": eps,
                    "min_samples": min_samples,
                    "params": f"eps={eps}, min_samples={min_samples}",
                    "fit_time_sec": round(fit_db, 3),
                    **m_db,
                }
                dbscan_sweep_rows.append(row_db)
                # Select representative DBSCAN run purely by UNSUPERVISED criterion:
                # highest silhouette among configs yielding >= 2 clusters and < 95% noise
                valid = (m_db["n_clusters_found"] >= 2) and (m_db["noise_pct"] < 95.0) and (not np.isnan(m_db["silhouette"]))
                if valid:
                    if best_db_row is None or m_db["silhouette"] > best_db_row["silhouette"]:
                        best_db_row = row_db
                        best_db_labels = lbl_db
                        best_db_obj = db

        # Fallback if no valid multi-cluster DBSCAN was found (report honestly!)
        if best_db_row is None:
            cand = [r for r in dbscan_sweep_rows if r["feature"] == feat_name]
            best_db_row = cand[len(cand) // 2]
            best_db_obj = DBSCAN(eps=best_db_row["eps"], min_samples=best_db_row["min_samples"], n_jobs=-1)
            best_db_labels = best_db_obj.fit_predict(X)

        main_rows.append({k: v for k, v in best_db_row.items() if k not in ("eps", "min_samples")})
        stored_labels[f"dbscan__{feat_name}"] = best_db_labels.astype(np.int32)
        joblib.dump(best_db_obj, CLU_MODELS_DIR / f"dbscan_{feat_name}.joblib", compress=3)
        print(
            f"    DBSCAN (best)    | clusters={best_db_row['n_clusters_found']:2d} | noise={best_db_row['n_noise']:4d} ({best_db_row['noise_pct']:.1f}%) | "
            f"sil={best_db_row['silhouette']} | ARI={best_db_row['ari']:.4f} | NMI={best_db_row['nmi']:.4f} ({best_db_row['params']})"
        )

    main_df = pd.DataFrame(main_rows)
    main_df.to_csv(RESULTS_DIR / "clustering_main_comparison.csv", index=False)

    dbscan_df = pd.DataFrame(dbscan_sweep_rows)
    dbscan_df.to_csv(RESULTS_DIR / "clustering_dbscan_sweep.csv", index=False)

    # -----------------------------------------------------------------------
    # 2. Cluster count (k) & hyperparameter sweeps on pca_50 and ae_32
    # -----------------------------------------------------------------------
    print("\n  --- Sweeping cluster counts k in {6, 8, 10, 12, 15, 20} ---")
    k_values = [6, 8, 10, 12, 15, 20]
    sweep_rows: List[Dict[str, Any]] = []
    gmm_bic_rows: List[Dict[str, Any]] = []

    for feat_name in ["pca_50", "ae_32"]:
        X = feat_map[feat_name]
        for k in k_values:
            # k-Means
            t0 = time.perf_counter()
            km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
            lbl = km.fit_predict(X)
            sweep_rows.append({"algorithm": "k-Means", "feature": feat_name, "k": k, "params": f"k={k}", "fit_time_sec": round(time.perf_counter() - t0, 3), **_evaluate_clustering(X, lbl, y_sub, wcss=float(km.inertia_))})

            # Mini-Batch k-Means
            t0 = time.perf_counter()
            mb = MiniBatchKMeans(n_clusters=k, batch_size=256, n_init=10, random_state=SEED)
            lbl = mb.fit_predict(X)
            sweep_rows.append({"algorithm": "Mini-Batch k-Means", "feature": feat_name, "k": k, "params": f"k={k}", "fit_time_sec": round(time.perf_counter() - t0, 3), **_evaluate_clustering(X, lbl, y_sub, wcss=float(mb.inertia_))})

            # GMM (diag) + BIC/AIC
            t0 = time.perf_counter()
            gmm_d = GaussianMixture(n_components=k, covariance_type="diag", n_init=2, reg_covar=1e-4, random_state=SEED)
            lbl = gmm_d.fit_predict(X)
            fit_g = time.perf_counter() - t0
            ev_g = _evaluate_clustering(X, lbl, y_sub, wcss=None)
            sweep_rows.append({"algorithm": "GMM (diag)", "feature": feat_name, "k": k, "params": f"k={k}, cov=diag", "fit_time_sec": round(fit_g, 3), **ev_g})
            gmm_bic_rows.append({"feature": feat_name, "cov_type": "diag", "k": k, "bic": float(gmm_d.bic(X)), "aic": float(gmm_d.aic(X)), "ari": ev_g["ari"], "nmi": ev_g["nmi"]})

            # Agglomerative (Ward)
            t0 = time.perf_counter()
            agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
            lbl = agg.fit_predict(X)
            sweep_rows.append({"algorithm": "Agglomerative (Ward)", "feature": feat_name, "k": k, "params": f"k={k}, ward", "fit_time_sec": round(time.perf_counter() - t0, 3), **_evaluate_clustering(X, lbl, y_sub, wcss=None)})

            # Spectral
            t0 = time.perf_counter()
            spec = SpectralClustering(n_clusters=k, affinity="nearest_neighbors", n_neighbors=15, assign_labels="kmeans", random_state=SEED, n_jobs=-1)
            lbl = spec.fit_predict(X)
            sweep_rows.append({"algorithm": "Spectral", "feature": feat_name, "k": k, "params": f"k={k}, nn=15", "fit_time_sec": round(time.perf_counter() - t0, 3), **_evaluate_clustering(X, lbl, y_sub, wcss=None)})

    # Extra algorithm parameter ablations (GMM covariance types, Agglomerative linkages, Spectral n_neighbors, PCA dim sweep)
    ablation_rows: List[Dict[str, Any]] = []
    for feat_name in ["pca_50", "ae_32"]:
        X = feat_map[feat_name]
        for cov in ["spherical", "tied", "diag", "full"]:
            try:
                t0 = time.perf_counter()
                g = GaussianMixture(n_components=10, covariance_type=cov, n_init=2, reg_covar=1e-4, random_state=SEED)
                lbl = g.fit_predict(X)
                fit_s = time.perf_counter() - t0
                ev = _evaluate_clustering(X, lbl, y_sub)
                ablation_rows.append({"algorithm": "GMM", "feature": feat_name, "param_name": "covariance_type", "param_value": cov, "fit_time_sec": round(fit_s, 3), **ev})
                if cov == "full":
                    stored_labels[f"gmm_full__{feat_name}"] = lbl.astype(np.int32)
                    joblib.dump(g, CLU_MODELS_DIR / f"gmm_full_{feat_name}_k10.joblib", compress=3)
            except Exception as e:
                print(f"    GMM cov={cov} on {feat_name} failed: {e}")

        for link in ["ward", "complete", "average"]:
            t0 = time.perf_counter()
            a = AgglomerativeClustering(n_clusters=10, linkage=link)
            lbl = a.fit_predict(X)
            ablation_rows.append({"algorithm": "Agglomerative", "feature": feat_name, "param_name": "linkage", "param_value": link, "fit_time_sec": round(time.perf_counter() - t0, 3), **_evaluate_clustering(X, lbl, y_sub)})

        for nn_k in [10, 15, 25, 40]:
            t0 = time.perf_counter()
            sp = SpectralClustering(n_clusters=10, affinity="nearest_neighbors", n_neighbors=nn_k, assign_labels="kmeans", random_state=SEED, n_jobs=-1)
            lbl = sp.fit_predict(X)
            ablation_rows.append({"algorithm": "Spectral", "feature": feat_name, "param_name": "n_neighbors", "param_value": str(nn_k), "fit_time_sec": round(time.perf_counter() - t0, 3), **_evaluate_clustering(X, lbl, y_sub)})

    # PCA dimension sweep for k-Means (k=10)
    pca_sweep_rows: List[Dict[str, Any]] = []
    pca_full = joblib.load(CLU_MODELS_DIR.parent / "preprocessors" / "pca_200.joblib")
    X_pca_sub_200 = pca_full.transform(features.train["norm"][sub])
    for d in CLU_PCA_SWEEP_LIST:
        Xd = X_pca_sub_200[:, :d]
        km_d = KMeans(n_clusters=10, n_init=10, random_state=SEED)
        t0 = time.perf_counter()
        lbl_d = km_d.fit_predict(Xd)
        fit_d = time.perf_counter() - t0
        pca_sweep_rows.append({"pca_dim": d, "algorithm": "k-Means (k=10)", "fit_time_sec": round(fit_d, 3), **_evaluate_clustering(Xd, lbl_d, y_sub, wcss=float(km_d.inertia_))})

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(RESULTS_DIR / "clustering_k_sweep.csv", index=False)
    pd.DataFrame(gmm_bic_rows).to_csv(RESULTS_DIR / "clustering_gmm_bic_aic.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(RESULTS_DIR / "clustering_param_ablations.csv", index=False)
    pd.DataFrame(pca_sweep_rows).to_csv(RESULTS_DIR / "clustering_pca_dim_sweep.csv", index=False)

    # -----------------------------------------------------------------------
    # 3. Full-50,000 scalability benchmark (k-Means, Mini-Batch k-Means, GMM-diag)
    #    Documented SEPARATELY from the shared 5,000-sample matrix!
    # -----------------------------------------------------------------------
    print("\n  --- Full 50,000-sample scalability check (k-Means, MiniBatch k-Means, GMM-diag) ---")
    full_rows: List[Dict[str, Any]] = []
    full_feat_map = {
        "pca_50": features.train["pca_50"],
        "ae_32": ae_latents["train_latent"],
    }
    for feat_name, X_full in full_feat_map.items():
        # Evaluate silhouette on the fixed 5,000-sample subset for speed & consistency
        for algo_name, ctor in [
            ("k-Means", lambda: KMeans(n_clusters=10, n_init=10, random_state=SEED)),
            ("Mini-Batch k-Means", lambda: MiniBatchKMeans(n_clusters=10, batch_size=512, n_init=10, random_state=SEED)),
            ("GMM (diag)", lambda: GaussianMixture(n_components=10, covariance_type="diag", n_init=3, reg_covar=1e-4, random_state=SEED)),
        ]:
            obj = ctor()
            t0 = time.perf_counter()
            lbl_full = obj.fit_predict(X_full)
            fit_s = time.perf_counter() - t0
            wcss = float(obj.inertia_) if hasattr(obj, "inertia_") else None
            # Silhouette on sub indices to keep runtime fast; external metrics on ALL 50,000
            intl_sub = _safe_internal_metrics(X_full[sub], lbl_full[sub])
            full_rows.append(
                {
                    "algorithm": algo_name,
                    "feature": feat_name,
                    "n_samples_fit": int(len(X_full)),
                    "n_samples_internal_eval": int(len(sub)),
                    "fit_time_sec": round(fit_s, 3),
                    "silhouette_on_5k_sub": round(intl_sub["silhouette"], 6),
                    "davies_bouldin_on_5k_sub": round(intl_sub["davies_bouldin"], 6),
                    "calinski_harabasz_on_5k_sub": round(intl_sub["calinski_harabasz"], 4),
                    "wcss_full_50k": round(wcss, 4) if wcss is not None else float("nan"),
                    "ari_full_50k": round(float(adjusted_rand_score(data.y_train, lbl_full)), 6),
                    "nmi_full_50k": round(float(normalized_mutual_info_score(data.y_train, lbl_full)), 6),
                    "homogeneity_full_50k": round(float(homogeneity_score(data.y_train, lbl_full)), 6),
                    "completeness_full_50k": round(float(completeness_score(data.y_train, lbl_full)), 6),
                    "v_measure_full_50k": round(float(v_measure_score(data.y_train, lbl_full)), 6),
                }
            )
            print(f"    [50k] {algo_name:20s} ({feat_name}) | ARI={full_rows[-1]['ari_full_50k']:.4f} | NMI={full_rows[-1]['nmi_full_50k']:.4f} ({fit_s:.2f}s)")
    pd.DataFrame(full_rows).to_csv(RESULTS_DIR / "clustering_full50k_scalability.csv", index=False)

    # -----------------------------------------------------------------------
    # 4. Cluster sizes, digit distributions, and representative image indices
    #    For each algorithm, pick its best representation (for display) AND also
    #    save full table on 'ae_32' and 'pca_50'.
    # -----------------------------------------------------------------------
    cluster_size_rows: List[Dict[str, Any]] = []
    digit_dist_rows: List[Dict[str, Any]] = []
    rep_images_meta: Dict[str, Dict[str, List[int]]] = {}

    for key, lbls in stored_labels.items():
        if "__" not in key:
            continue
        algo_tag, feat_name = key.split("__", 1)
        X_rep = feat_map[feat_name]
        # Representative indices for all algorithms on ae_32 and pca_50
        if feat_name in ("ae_32", "pca_50"):
            rep_images_meta[key] = _find_representative_indices(X_rep, lbls, n_per_cluster=6)

        for cid in sorted(np.unique(lbls)):
            mask = lbls == cid
            cnt = int(mask.sum())
            digit_counts = [int((y_sub[mask] == d).sum()) for d in range(10)]
            maj_digit = int(np.argmax(digit_counts))
            purity = float(max(digit_counts) / max(cnt, 1))
            cluster_size_rows.append(
                {
                    "run_key": key,
                    "algorithm": algo_tag,
                    "feature": feat_name,
                    "cluster_id": int(cid),
                    "is_noise": bool(cid == -1),
                    "size": cnt,
                    "pct_of_subset": round(100.0 * cnt / len(lbls), 3),
                    "majority_digit": maj_digit,
                    "purity": round(purity, 4),
                }
            )
            dist_row = {
                "run_key": key,
                "algorithm": algo_tag,
                "feature": feat_name,
                "cluster_id": int(cid),
                "size": cnt,
                "majority_digit": maj_digit,
                "purity": round(purity, 4),
            }
            for d in range(10):
                dist_row[f"digit_{d}"] = digit_counts[d]
            digit_dist_rows.append(dist_row)

    sizes_df = pd.DataFrame(cluster_size_rows)
    sizes_df.to_csv(RESULTS_DIR / "clustering_cluster_sizes.csv", index=False)
    dists_df = pd.DataFrame(digit_dist_rows)
    dists_df.to_csv(RESULTS_DIR / "clustering_digit_distributions.csv", index=False)
    save_json(rep_images_meta, RESULTS_DIR / "clustering_representative_indices.json")

    # -----------------------------------------------------------------------
    # 5. Compute 2D PCA, t-SNE, and UMAP projections for BOTH pca_50 and ae_32
    # -----------------------------------------------------------------------
    pca50_pca2, pca50_tsne2, pca50_umap2 = _compute_2d_embeddings(feat_map["pca_50"], "pca_50")
    ae32_pca2, ae32_tsne2, ae32_umap2 = _compute_2d_embeddings(feat_map["ae_32"], "ae_32")

    np.savez_compressed(
        DATA_DIR / "clustering_visual_bundle.npz",
        sub_idx_in_train=sub,
        y_sub=y_sub,
        pca50_pca2=pca50_pca2,
        pca50_tsne2=pca50_tsne2,
        pca50_umap2=pca50_umap2,
        ae32_pca2=ae32_pca2,
        ae32_tsne2=ae32_tsne2,
        ae32_umap2=ae32_umap2,
        **{f"kdist_{k}": v for k, v in kdist_curves.items()},
        **{f"lbl_{k}": v for k, v in stored_labels.items()},
    )

    save_json(
        {
            "shared_subset_size": int(len(sub)),
            "subset_source": "Stratified subset of the 50,000-sample training split (seed=42)",
            "labels_used_during_fitting": False,
            "internal_metric_comparability_warning": (
                "Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index, and WCSS "
                "depend on the geometry and scale of the input feature space. They are ONLY "
                "comparable across clustering algorithms evaluated on the EXACT SAME feature "
                "representation, and are NOT directly comparable across raw, norm, pca_50, and ae_32."
            ),
            "wcss_applicability": "WCSS (inertia) is reported only for centroid-based objectives (k-Means and Mini-Batch k-Means) and left NaN for GMM, Agglomerative, Spectral, and DBSCAN.",
            "dbscan_selection_criterion": "For the summary comparison matrix, DBSCAN (eps, min_samples) was chosen per feature space purely by highest non-noise Silhouette score among runs producing >=2 clusters and <95% noise. All swept configs are recorded in clustering_dbscan_sweep.csv.",
        },
        RESULTS_DIR / "clustering_protocol_notes.json",
    )

    return main_df, dbscan_df, sweep_df
