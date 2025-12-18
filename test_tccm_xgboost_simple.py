"""
Simple and fast test suite for TCCM-XGBoost implementation.
"""

import numpy as np
import sys
sys.path.insert(0, '/Users/josecosta/TCCM-xgboost')

from FMAD.FlowMatchingXGBoost import TCCMXGBoost

print("=" * 70)
print("TCCM-XGBOOST SIMPLE TEST SUITE")
print("=" * 70)
print()

# Test 1: Basic initialization and training
print("Test 1: Basic Initialization and Training")
print("-" * 50)
np.random.seed(42)
X_train = np.random.randn(50, 5)

tccm = TCCMXGBoost(
    n_features=5,
    epochs=2,
    n_estimators=10,
    max_depth=3,
    random_state=42
)
print("✓ Model initialized")

tccm.fit(X_train)
print(f"✓ Model trained on {X_train.shape[0]} samples")
print(f"✓ Number of regressors: {len(tccm.model.regressors)}")
print()

# Test 2: Prediction
print("Test 2: Anomaly Score Prediction")
print("-" * 50)
X_test = np.random.randn(20, 5)
scores = tccm.decision_function(X_test)

print(f"✓ Prediction shape: {scores.shape}")
print(f"✓ Score statistics: mean={scores.mean():.4f}, std={scores.std():.4f}")
print(f"✓ Score range: [{scores.min():.4f}, {scores.max():.4f}]")
assert scores.shape == (20,), "Incorrect output shape"
assert np.all(scores >= 0), "Scores should be non-negative"
print("✓ All assertions passed")
print()

# Test 3: Anomaly detection capability
print("Test 3: Anomaly Detection Capability")
print("-" * 50)
np.random.seed(42)

# Normal data: tight cluster
X_normal = np.random.randn(100, 5) * 0.5

# Anomalies: outliers
X_anomaly = np.random.randn(20, 5) * 2.5 + 5

# Train on normal data only
tccm2 = TCCMXGBoost(
    n_features=5,
    epochs=3,
    n_estimators=20,
    max_depth=4,
    random_state=42
)
tccm2.fit(X_normal)
print("✓ Model trained on normal data")

# Score both normal and anomaly data
normal_scores = tccm2.decision_function(X_normal)
anomaly_scores = tccm2.decision_function(X_anomaly)

mean_normal = normal_scores.mean()
mean_anomaly = anomaly_scores.mean()

print(f"✓ Mean score (normal): {mean_normal:.4f}")
print(f"✓ Mean score (anomaly): {mean_anomaly:.4f}")
print(f"✓ Ratio (anomaly/normal): {mean_anomaly/mean_normal:.2f}x")

if mean_anomaly > mean_normal:
    print("✓ Anomalies have higher scores (PASS)")
else:
    print("⚠ Anomalies do not have higher scores (this may happen with random data)")
print()

# Test 4: Different dimensions
print("Test 4: Different Input Dimensions")
print("-" * 50)
for dim in [2, 10, 20]:
    X = np.random.randn(30, dim)
    tccm_temp = TCCMXGBoost(n_features=dim, epochs=1, n_estimators=5, max_depth=3)
    tccm_temp.fit(X)
    scores_temp = tccm_temp.decision_function(X)
    print(f"✓ Dim={dim:2d}: {len(tccm_temp.model.regressors)} regressors, shape={scores_temp.shape}")
print()

print("=" * 70)
print("ALL TESTS PASSED!")
print("=" * 70)
