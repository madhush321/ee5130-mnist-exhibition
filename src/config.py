"""Central configuration, fixed random seeds, paths, and environment capture."""

from __future__ import annotations

import json
import os
import platform
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np

# ---------------------------------------------------------------------------
# Reproducibility seeds
# ---------------------------------------------------------------------------
SEED: int = 42
SECONDARY_SEEDS = [42]

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
FIGURES_DIR: Path = PROJECT_ROOT / "figures"

CLF_MODELS_DIR: Path = MODELS_DIR / "classification"
CLU_MODELS_DIR: Path = MODELS_DIR / "clustering"
PREP_MODELS_DIR: Path = MODELS_DIR / "preprocessors"

CLF_FIGURES_DIR: Path = FIGURES_DIR / "classification"
CLU_FIGURES_DIR: Path = FIGURES_DIR / "clustering"

for _d in (
    DATA_DIR,
    MODELS_DIR,
    CLF_MODELS_DIR,
    CLU_MODELS_DIR,
    PREP_MODELS_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    CLF_FIGURES_DIR,
    CLU_FIGURES_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Official MNIST & Validation split configuration
# ---------------------------------------------------------------------------
TOTAL_OFFICIAL_TRAIN: int = 60000
VAL_SIZE: int = 10000          # Stratified split taken from official 60k train
TRAIN_SIZE: int = 50000        # Remaining official train images
TEST_SIZE: int = 10000         # Official test set (used ONLY for final evaluation)

# Documented subsets (used ONLY where full 50k is computationally prohibitive)
# All methods being compared directly share the EXACT same subset indices.
CLF_TUNE_SUBSET_SIZE: int = 15000        # Stratified subset of train for expensive hyperparameter sweeps (e.g. SVM RBF, k-NN)
CLF_FEAT_COMP_SUBSET_SIZE: int = 15000   # Shared stratified subset of train for fast apples-to-apples feature comparison
CLF_LC_SUBSET_SIZES = [2000, 5000, 10000, 20000, 35000, 50000]
CLF_SLOW_LC_SUBSET_SIZES = [1000, 2500, 5000, 10000, 15000]

CLU_MAIN_SUBSET_SIZE: int = 5000         # Shared stratified subset of train for ALL 6 clustering methods x 4 features
CLU_FULL_SCALABILITY_SIZE: int = 50000   # Full train set for scalable clustering methods (k-Means, MiniBatch k-Means, GMM-diag)

# Feature configurations
PCA_COMPONENTS_LIST = [30, 50, 100, 150]
CLU_PCA_COMPONENTS: int = 50
CLU_PCA_SWEEP_LIST = [10, 20, 30, 50, 100]
AE_LATENT_DIM: int = 32

# HOG descriptor settings (28x28 image -> 4x4 cells of 7x7 px -> 3x3 blocks of 2x2 cells x 9 bins = 324 dims)
HOG_CELL_SIZE: int = 7
HOG_BLOCK_SIZE: int = 2
HOG_ORIENTATIONS: int = 9


def set_global_seeds(seed: int = SEED) -> None:
    """Fix Python, NumPy, and TensorFlow (if available) random seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
        try:
            tf.keras.utils.set_random_seed(seed)
        except Exception:
            pass
    except Exception:
        pass


def collect_environment_info() -> Dict[str, Any]:
    """Capture hardware, OS, Python, and installed package versions."""
    import importlib
    import psutil

    info: Dict[str, Any] = {
        "seed": SEED,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "packages": {},
        "splits": {
            "official_train": TOTAL_OFFICIAL_TRAIN,
            "train_split": TRAIN_SIZE,
            "val_split": VAL_SIZE,
            "official_test": TEST_SIZE,
        },
        "documented_subsets": {
            "clf_feature_comparison_train_subset": CLF_FEAT_COMP_SUBSET_SIZE,
            "clf_expensive_tuning_train_subset": CLF_TUNE_SUBSET_SIZE,
            "clu_main_shared_train_subset": CLU_MAIN_SUBSET_SIZE,
            "clu_full_scalability_train_size": CLU_FULL_SCALABILITY_SIZE,
        },
    }

    pkgs = [
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "matplotlib",
        "tensorflow",
        "keras",
        "umap-learn",
        "joblib",
        "pillow",
        "tqdm",
    ]
    import_map = {
        "scikit-learn": "sklearn",
        "umap-learn": "umap",
        "pillow": "PIL",
    }
    for pkg in pkgs:
        mod_name = import_map.get(pkg, pkg)
        try:
            m = importlib.import_module(mod_name)
            info["packages"][pkg] = getattr(m, "__version__", "installed")
        except Exception as e:
            info["packages"][pkg] = f"unavailable ({e})"

    try:
        import tensorflow as tf

        info["tf_gpus"] = [str(g) for g in tf.config.list_physical_devices("GPU")]
    except Exception:
        info["tf_gpus"] = []

    return info


def save_json(obj: Any, path: Path) -> None:
    """Save a JSON-serializable object cleanly (handling numpy scalars/arrays)."""
    def _default(o: Any) -> Any:
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)
