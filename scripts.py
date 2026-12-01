import numpy as np
import os
import sys
import xgboost as xgb

dir_name = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(dir_name, ".", "class"))

from xgboost_class import XGBoostRegressor

# ---------- fake quadratic data ----------
rng = np.random.default_rng(42)

X = rng.uniform(-5, 5, size=(500, 1))
y = 3 * X[:, 0]**2 - 2 * X[:, 0] + 5 + rng.normal(0, 2, size=500)   # y = 3x^2 - 2x + 5 + noise

split = 400
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

# ---------- shared parameters ----------
params = dict(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    reg_lambda=1.0,
    gamma=0.0,
    min_child_weight=1.0,
)
base_score = float(np.mean(y_train))

# ---------- your implementation ----------
my_model = XGBoostRegressor(**params, base_score=base_score)
my_model.train(X_train, y_train)
my_pred = my_model.predict(X_test)

# ---------- official library ----------
lib_model = xgb.XGBRegressor(
    **params,
    base_score=base_score,
    tree_method="exact",      # same algorithm as yours (Algorithm 1)
    subsample=1.0,
    colsample_bytree=1.0,
    n_jobs=1,
    random_state=0,
)
lib_model.fit(X_train, y_train)
lib_pred = lib_model.predict(X_test)

# ---------- compare ----------
print(f"Custom XGBoost  MSE: {mse(y_test, my_pred):.4f}")
print(f"Official XGBoost MSE: {mse(y_test, lib_pred):.4f}")
print(f"MSE between the two predictions: {mse(my_pred, lib_pred):.6f}")
