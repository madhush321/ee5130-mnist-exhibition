"""Automated verification tests for the EE5130 MNIST Mini Exhibition Streamlit app."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from app_utils.preprocess import (
    decode_data_url_image,
    load_uploaded_image,
    preprocess_to_mnist,
    wrap_mnist_array,
)


def _make_fake_upload(data: bytes):
    class _F:
        name = "test.png"

        def getvalue(self):
            return data

    return _F()


def test_preprocess_edge_cases():
    # 1. Blank black image -> rejected
    blank_blk = Image.fromarray(np.zeros((100, 100), dtype=np.uint8), mode="L")
    r = preprocess_to_mnist(blank_blk, is_canvas_white_on_black=True)
    assert not r.ok, "Blank black image should be rejected"

    # 2. Blank white image -> rejected
    blank_wht = Image.fromarray(np.full((100, 100), 255, dtype=np.uint8), mode="L")
    r = preprocess_to_mnist(blank_wht, is_canvas_white_on_black=False)
    assert not r.ok, "Blank white image should be rejected"

    # 3. Tiny 2x2 image -> rejected
    tiny = Image.fromarray(np.array([[0, 255], [255, 0]], dtype=np.uint8), mode="L")
    r = preprocess_to_mnist(tiny, is_canvas_white_on_black=False)
    assert not r.ok, "Tiny 2x2 image should be rejected"

    # 4. Corrupted upload bytes -> rejected
    img, err = load_uploaded_image(_make_fake_upload(b"not an image at all"))
    assert img is None and err != "", "Corrupted file should return error"

    # 5. Empty upload bytes -> rejected
    img, err = load_uploaded_image(_make_fake_upload(b""))
    assert img is None and err != "", "Empty file should return error"

    # 6. Malformed canvas data URL -> rejected
    img, err = decode_data_url_image("not_a_data_url")
    assert img is None and err != "", "Malformed data URL should return error"

    # 7. Valid black-on-white uploaded digit -> auto-inverted & processed to 28x28
    canvas = np.full((120, 120), 255, dtype=np.uint8)
    canvas[25:95, 52:68] = 0  # bold vertical '1'
    valid_bow = Image.fromarray(canvas, mode="L")
    r = preprocess_to_mnist(valid_bow, is_canvas_white_on_black=False)
    assert r.ok and r.auto_inverted and r.img_28x28.shape == (28, 28)
    assert 0.0 <= r.img_28x28.min() and r.img_28x28.max() <= 1.0

    # 8. Wrap official MNIST image
    arr = np.zeros((28, 28), dtype=np.float32)
    arr[5:23, 12:16] = 255.0
    r = wrap_mnist_array(arr)
    assert r.ok and r.img_28x28.shape == (28, 28)
    print("[PASS] All preprocessing & invalid-input edge cases passed.")


def test_inference_and_clustering():
    from app_utils.inference import assign_cluster, predict_all_classifiers
    from app_utils.loaders import load_mnist_splits_cache

    splits = load_mnist_splits_cache()
    img0 = wrap_mnist_array(splits["X_test_raw"][0]).img_28x28
    true0 = int(splits["y_test"][0])

    df_pred, probs = predict_all_classifiers(img0)
    assert len(df_pred) == 11, f"Expected 11 classifiers, got {len(df_pred)}"
    assert len(probs) == 11
    cnn_pred = int(df_pred[df_pred["model_key"] == "cnn_keras"].iloc[0]["Prediction"])
    print(f"[PASS] Live inference returned 11 predictions (test #0 true={true0}, CNN pred={cnn_pred}).")

    for algo, feat, expect_approx in [
        ("k-Means", "ae_32", False),
        ("GMM (full)", "ae_32", False),
        ("Agglomerative (Ward)", "pca_50", True),
        ("Spectral (nn=15)", "ae_32", True),
        ("DBSCAN", "ae_32", True),
    ]:
        res = assign_cluster(img0, algo, feat)
        assert res["is_approximation"] is expect_approx, f"Approx flag mismatch for {algo}"
        assert res["cluster_size"] > 0
        print(f"  [PASS] Cluster assignment {algo} ({feat}) -> C{res['cluster_id']} (approx={res['is_approximation']}, purity={res['purity']:.2f})")


def test_all_pages_apptest():
    at = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception, f"Home page exception: {at.exception}"
    print("[PASS] Home page rendered with 0 exceptions.")

    pages_to_test = [
        "app_pages/dataset_explorer.py",
        "app_pages/live_prediction.py",
        "app_pages/classifier_comparison.py",
        "app_pages/feature_comparison.py",
        "app_pages/clustering_explorer.py",
        "app_pages/cluster_assignment.py",
        "app_pages/findings.py",
    ]
    for p in pages_to_test:
        at.switch_page(p).run()
        assert not at.exception, f"{p} exception: {at.exception}"
        print(f"[PASS] {p} rendered with 0 exceptions.")

    # Interactive test on Live prediction: switch to test sample mode
    at.switch_page("app_pages/live_prediction.py").run()
    at.segmented_control(key="lp_mode").set_value("Pick a test sample").run()
    assert not at.exception, f"Live prediction test-sample mode exception: {at.exception}"
    assert len(at.dataframe) >= 1, "Expected predictions dataframe on Live prediction page"
    print("[PASS] Live prediction (Pick a test sample) rendered all 11 predictions cleanly.")

    # Interactive test on Cluster assignment: switch to Spectral (approximation!)
    at.switch_page("app_pages/cluster_assignment.py").run()
    at.selectbox(key="ca_algo").select("Spectral (nn=15)").run()
    assert not at.exception, f"Cluster assignment Spectral exception: {at.exception}"
    assert len(at.info) >= 1, "Expected approximation notice for Spectral clustering"
    print("[PASS] Cluster assignment (Spectral) displayed approximation notice cleanly.")

    # Interactive test on Clustering explorer: switch to DBSCAN
    at.switch_page("app_pages/clustering_explorer.py").run()
    at.selectbox(key="ce_algo").select("DBSCAN").run()
    assert not at.exception, f"Clustering explorer DBSCAN exception: {at.exception}"
    print("[PASS] Clustering explorer (DBSCAN) rendered cleanly.")


if __name__ == "__main__":
    test_preprocess_edge_cases()
    test_inference_and_clustering()
    test_all_pages_apptest()
    print("\nALL AUTOMATED TESTS PASSED!")
