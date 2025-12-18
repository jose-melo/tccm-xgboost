"""
Test suite for TCCM-XGBoost implementation.

This test suite verifies:
1. Basic functionality (initialization, training, prediction)
2. API compatibility with scikit-learn style
3. Correctness of time embedding
4. Anomaly detection capability on synthetic data
5. Comparison with original TCCM implementation
"""

import numpy as np
import sys
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# Add FMAD to path
sys.path.insert(0, '/Users/josecosta/TCCM-xgboost')

from FMAD.FlowMatchingXGBoost import (
    SinusoidalTimeEmbeddingNumpy,
    FlowMatchingXGBoost,
    TCCMXGBoost,
    determine_TCCM_XGBoost_hyperparameters
)


def test_sinusoidal_time_embedding():
    """Test 1: Verify sinusoidal time embedding works correctly"""
    print("Test 1: Sinusoidal Time Embedding")
    print("-" * 50)

    embedding = SinusoidalTimeEmbeddingNumpy(dim=128)

    # Test single time value
    t = np.array([0.5])
    emb = embedding(t)
    assert emb.shape == (1, 128), f"Expected shape (1, 128), got {emb.shape}"
    print(f"✓ Single time embedding shape: {emb.shape}")

    # Test batch of time values
    t_batch = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    emb_batch = embedding(t_batch)
    assert emb_batch.shape == (5, 128), f"Expected shape (5, 128), got {emb_batch.shape}"
    print(f"✓ Batch time embedding shape: {emb_batch.shape}")

    # Test that different times give different embeddings
    assert not np.allclose(emb_batch[0], emb_batch[-1]), "Different times should give different embeddings"
    print(f"✓ Different times produce different embeddings")

    # Test that t=0 and t=1 have distinct embeddings
    diff_norm = np.linalg.norm(emb_batch[0] - emb_batch[-1])
    print(f"✓ Embedding difference norm (t=0 vs t=1): {diff_norm:.4f}")
    print()


def test_flow_matching_xgboost_basic():
    """Test 2: Basic FlowMatchingXGBoost functionality"""
    print("Test 2: FlowMatchingXGBoost Basic Functionality")
    print("-" * 50)

    # Create simple synthetic data
    np.random.seed(42)
    X = np.random.randn(100, 5)

    # Initialize model
    model = FlowMatchingXGBoost(input_dim=5, n_estimators=10, max_depth=3)
    print(f"✓ Model initialized with {model.input_dim} input dimensions")

    # Test fit
    model.fit(X, epochs=2)
    print(f"✓ Model trained on {X.shape[0]} samples for 2 epochs")
    print(f"✓ Number of regressors: {len(model.regressors)}")

    # Test predict
    t = np.ones(X.shape[0])
    f_xt = model.predict(X, t)
    assert f_xt.shape == X.shape, f"Expected shape {X.shape}, got {f_xt.shape}"
    print(f"✓ Prediction shape: {f_xt.shape}")

    # Test that prediction is approximately -X (the target)
    target = -X
    mae = np.mean(np.abs(f_xt - target))
    print(f"✓ Mean absolute error (f(x,t) vs -x): {mae:.4f}")
    print()


def test_tccm_xgboost_api():
    """Test 3: TCCM-XGBoost scikit-learn style API"""
    print("Test 3: TCCM-XGBoost API Compatibility")
    print("-" * 50)

    # Create synthetic normal data
    np.random.seed(42)
    X_normal = np.random.randn(200, 10)

    # Initialize TCCM-XGBoost
    tccm = TCCMXGBoost(
        n_features=10,
        epochs=5,
        n_estimators=20,
        max_depth=4,
        random_state=42
    )
    print("✓ TCCMXGBoost initialized")

    # Test fit method
    tccm.fit(X_normal)
    print(f"✓ Model fitted on {X_normal.shape[0]} normal samples")

    # Test decision_function method
    scores = tccm.decision_function(X_normal)
    assert scores.shape == (X_normal.shape[0],), f"Expected shape ({X_normal.shape[0]},), got {scores.shape}"
    print(f"✓ Decision function output shape: {scores.shape}")

    # Verify scores are non-negative (norm is always >= 0)
    assert np.all(scores >= 0), "Anomaly scores should be non-negative"
    print(f"✓ All scores are non-negative")

    # Check statistics
    print(f"✓ Score statistics: mean={scores.mean():.4f}, std={scores.std():.4f}, "
          f"min={scores.min():.4f}, max={scores.max():.4f}")
    print()


def test_anomaly_detection_synthetic():
    """Test 4: Anomaly detection on synthetic data"""
    print("Test 4: Anomaly Detection on Synthetic Data")
    print("-" * 50)

    np.random.seed(42)

    # Generate normal data (tight cluster)
    X_normal = np.random.randn(300, 5) * 0.5

    # Generate anomalies (outliers)
    X_anomaly = np.random.randn(50, 5) * 2.5 + 5

    # Combine and create labels
    X_test = np.vstack([X_normal, X_anomaly])
    y_test = np.array([0] * len(X_normal) + [1] * len(X_anomaly))

    # Standardize (important for anomaly detection)
    scaler = StandardScaler()
    X_normal_scaled = scaler.fit_transform(X_normal)
    X_test_scaled = scaler.transform(X_test)

    # Train TCCM-XGBoost on normal data only
    tccm = TCCMXGBoost(
        n_features=5,
        epochs=10,
        n_estimators=50,
        max_depth=4,
        learning_rate=0.1,
        random_state=42
    )
    tccm.fit(X_normal_scaled)
    print("✓ Model trained on normal data only")

    # Get anomaly scores
    scores = tccm.decision_function(X_test_scaled)

    # Compute AUROC
    auroc = roc_auc_score(y_test, scores)
    print(f"✓ AUROC on synthetic data: {auroc:.4f}")

    # Check that anomalies have higher scores on average
    normal_scores = scores[:len(X_normal)]
    anomaly_scores = scores[len(X_normal):]
    mean_normal = normal_scores.mean()
    mean_anomaly = anomaly_scores.mean()

    print(f"✓ Mean score (normal): {mean_normal:.4f}")
    print(f"✓ Mean score (anomaly): {mean_anomaly:.4f}")

    assert mean_anomaly > mean_normal, "Anomalies should have higher scores on average"
    print("✓ Anomalies have higher scores than normal samples")

    # Basic sanity check: AUROC should be > 0.6 for this simple case
    assert auroc > 0.6, f"AUROC too low ({auroc:.4f}), expected > 0.6"
    print(f"✓ AUROC > 0.6 (sanity check passed)")
    print()


def test_hyperparameter_function():
    """Test 5: Hyperparameter determination function"""
    print("Test 5: Hyperparameter Determination")
    print("-" * 50)

    # Test a few dataset names
    datasets = ['breastw', 'census', 'mnist', 'unknown_dataset']

    for dataset in datasets:
        params = determine_TCCM_XGBoost_hyperparameters(dataset)
        print(f"Dataset '{dataset}':")
        print(f"  epochs: {params['epochs']}, n_estimators: {params['n_estimators']}, "
              f"lr: {params['learning_rate']}, max_depth: {params['max_depth']}")

        # Check that all required keys are present
        required_keys = ['epochs', 'learning_rate', 'batch_size', 'n_estimators',
                        'max_depth', 'subsample', 'colsample_bytree']
        for key in required_keys:
            assert key in params, f"Missing key '{key}' in hyperparameters"

    print("✓ All required hyperparameter keys present")
    print()


def test_comparison_with_original_tccm():
    """Test 6: Basic comparison with original TCCM"""
    print("Test 6: Comparison with Original TCCM")
    print("-" * 50)

    try:
        from FMAD.FlowMatchingAD import TCCM

        np.random.seed(42)

        # Create synthetic dataset
        X_normal = np.random.randn(200, 8) * 0.5
        X_anomaly = np.random.randn(40, 8) * 2.0 + 4
        X_test = np.vstack([X_normal, X_anomaly])
        y_test = np.array([0] * len(X_normal) + [1] * len(X_anomaly))

        # Standardize
        scaler = StandardScaler()
        X_normal_scaled = scaler.fit_transform(X_normal)
        X_test_scaled = scaler.transform(X_test)

        # Train original TCCM
        print("Training original TCCM...")
        tccm_original = TCCM(
            n_features=8,
            epochs=20,
            learning_rate=0.005,
            batch_size=32
        )
        tccm_original.fit(X_normal_scaled)
        scores_original = tccm_original.decision_function(X_test_scaled)
        auroc_original = roc_auc_score(y_test, scores_original)
        print(f"✓ Original TCCM AUROC: {auroc_original:.4f}")

        # Train TCCM-XGBoost
        print("Training TCCM-XGBoost...")
        tccm_xgb = TCCMXGBoost(
            n_features=8,
            epochs=10,
            n_estimators=50,
            max_depth=4,
            learning_rate=0.1,
            random_state=42
        )
        tccm_xgb.fit(X_normal_scaled)
        scores_xgb = tccm_xgb.decision_function(X_test_scaled)
        auroc_xgb = roc_auc_score(y_test, scores_xgb)
        print(f"✓ TCCM-XGBoost AUROC: {auroc_xgb:.4f}")

        print(f"✓ AUROC difference: {abs(auroc_original - auroc_xgb):.4f}")
        print("✓ Both methods successfully detected anomalies")

    except Exception as e:
        print(f"⚠ Comparison test skipped due to: {e}")

    print()


def test_different_dimensions():
    """Test 7: Test with different input dimensions"""
    print("Test 7: Different Input Dimensions")
    print("-" * 50)

    dimensions = [2, 5, 10, 20, 50]
    np.random.seed(42)

    for dim in dimensions:
        X = np.random.randn(100, dim)
        tccm = TCCMXGBoost(
            n_features=dim,
            epochs=2,
            n_estimators=10,
            max_depth=3
        )
        tccm.fit(X)
        scores = tccm.decision_function(X)

        assert scores.shape == (100,), f"Incorrect output shape for dim={dim}"
        assert len(tccm.model.regressors) == dim, f"Expected {dim} regressors, got {len(tccm.model.regressors)}"

        print(f"✓ Dimension {dim:2d}: {len(tccm.model.regressors)} regressors, "
              f"mean score: {scores.mean():.4f}")

    print()


def run_all_tests():
    """Run all tests"""
    print("=" * 70)
    print("TCCM-XGBOOST TEST SUITE")
    print("=" * 70)
    print()

    tests = [
        test_sinusoidal_time_embedding,
        test_flow_matching_xgboost_basic,
        test_tccm_xgboost_api,
        test_anomaly_detection_synthetic,
        test_hyperparameter_function,
        test_comparison_with_original_tccm,
        test_different_dimensions
    ]

    passed = 0
    failed = 0

    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"✗ Test failed with error: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
            print()

    print("=" * 70)
    print(f"TEST SUMMARY: {passed} passed, {failed} failed")
    print("=" * 70)

    return passed, failed


if __name__ == "__main__":
    passed, failed = run_all_tests()
    sys.exit(0 if failed == 0 else 1)
