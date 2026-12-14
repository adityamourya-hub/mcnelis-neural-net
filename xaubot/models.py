"""Small CPU models for offline XAU/USD research.

Every fitted transformation belongs to the training estimator. ``predict`` never
updates scalers, latent factors, centers, or model weights. All regression inputs
are numeric features and all regression outputs are basis points.

The neural regime gate is a blending weight, not a calibrated probability of a
market regime. The autoencoder has tanh encoding/decoding layers and is a modern
small approximation inspired by the book, not a verbatim MATLAB replication.
No recurrent/Elman model is implemented.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits


REGRESSOR_NAMES = (
    "zero", "ridge", "mlp", "jump", "regime", "pca_ridge",
    "autoencoder_ridge", "rbf_ridge",
)


def _matrix(X: Any, n_features: int | None = None) -> np.ndarray:
    try:
        array = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Features must be a numeric two-dimensional matrix.") from exc
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("Features must have shape (n_samples, n_features), both nonzero.")
    if n_features is not None and array.shape[1] != n_features:
        raise ValueError(f"Expected {n_features} features, received {array.shape[1]}.")
    if not np.isfinite(array).all():
        raise ValueError("Features contain NaN or infinite values; align complete rows first.")
    return array


def _target(y: Any, n_samples: int) -> np.ndarray:
    array = np.asarray(y, dtype=np.float64)
    if array.ndim != 1 or len(array) != n_samples:
        raise ValueError("Target must be a one-dimensional array aligned with features.")
    if not np.isfinite(array).all():
        raise ValueError("Target contains NaN or infinite values.")
    return array


def _record_fit(estimator: Any, X: np.ndarray, y: np.ndarray) -> list[str]:
    """Expose fit warnings on the caller instead of changing global filters."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with threadpool_limits(limits=1, user_api="blas"):
            estimator.fit(X, y)
    return [f"{w.category.__name__}: {w.message}" for w in caught]


def _solve(objective, initial: np.ndarray, max_iter: int) -> tuple[np.ndarray, dict]:
    with threadpool_limits(limits=1, user_api="blas"):
        result = minimize(
            objective, initial, method="L-BFGS-B", jac=True,
            options={"maxiter": max_iter, "ftol": 1e-10, "gtol": 1e-6,
                     "maxls": 25, "maxfun": max(100, max_iter * 8)},
        )
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        raise RuntimeError("Neural optimization produced nonfinite coefficients.")
    return result.x, {
        "success": bool(result.success), "iterations": int(result.nit),
        "objective": float(result.fun), "message": str(result.message),
        "method": "L-BFGS-B", "max_iter": int(max_iter),
    }


def _fit_jump(X: np.ndarray, y: np.ndarray, seed: int, max_iter: int,
              alpha: float, hidden: int = 4) -> tuple[dict, dict]:
    """Jointly fit a linear skip and a small tanh nonlinear component."""
    n, d = X.shape
    rng = np.random.default_rng(seed)
    linear = Ridge(alpha=alpha).fit(X, y)
    size_w = d * hidden
    initial = np.r_[
        rng.normal(0, 1.0 / np.sqrt(d), size_w), np.zeros(hidden),
        rng.normal(0, .2, hidden), linear.coef_, linear.intercept_,
    ]
    penalty = np.ones_like(initial)
    penalty[size_w:size_w + hidden] = 0
    penalty[-1] = 0

    def unpack(theta):
        W = theta[:size_w].reshape(d, hidden)
        b = theta[size_w:size_w + hidden]
        v = theta[size_w + hidden:size_w + 2 * hidden]
        beta = theta[size_w + 2 * hidden:-1]
        return W, b, v, beta, theta[-1]

    def objective(theta):
        W, b, v, beta, intercept = unpack(theta)
        h = np.tanh(X @ W + b)
        residual = h @ v + X @ beta + intercept - y
        r = residual / n
        hidden_gradient = r[:, None] * v * (1 - h * h)
        gradient = np.r_[
            (X.T @ hidden_gradient).ravel(), hidden_gradient.sum(axis=0),
            h.T @ r, X.T @ r, r.sum(),
        ]
        regularizer = alpha / n
        loss = .5 * np.mean(residual ** 2) + .5 * regularizer * np.sum(penalty * theta ** 2)
        gradient += regularizer * penalty * theta
        return float(loss), gradient

    theta, info = _solve(objective, initial, max_iter)
    W, b, v, beta, intercept = unpack(theta)
    return {"W": W, "b": b, "v": v, "beta": beta,
            "intercept": float(intercept)}, info


def _fit_regime(X: np.ndarray, y: np.ndarray, seed: int, max_iter: int,
                alpha: float) -> tuple[dict, dict]:
    """Shared linear component plus two sigmoid-gated nonlinear experts."""
    n, d = X.shape
    rng = np.random.default_rng(seed)
    linear = Ridge(alpha=alpha).fit(X, y)
    # [beta(d), intercept, W1(d), b1, v1, W2(d), b2, v2, gate(d), gate_bias]
    initial = np.r_[
        linear.coef_, linear.intercept_,
        rng.normal(0, 1.0 / np.sqrt(d), d), 0., .3,
        rng.normal(0, 1.0 / np.sqrt(d), d), 0., -.3,
        rng.normal(0, .6 / np.sqrt(d), d), 0.,
    ]
    penalty = np.ones_like(initial)
    penalty[[d, 2*d + 1, 3*d + 3, 4*d + 5]] = 0

    def unpack(theta):
        return (
            theta[:d], theta[d], theta[d+1:2*d+1], theta[2*d+1], theta[2*d+2],
            theta[2*d+3:3*d+3], theta[3*d+3], theta[3*d+4],
            theta[3*d+5:4*d+5], theta[4*d+5],
        )

    def objective(theta):
        beta, intercept, w1, b1, v1, w2, b2, v2, wg, bg = unpack(theta)
        h1, h2 = np.tanh(X @ w1 + b1), np.tanh(X @ w2 + b2)
        gate = expit(X @ wg + bg)
        residual = X @ beta + intercept + gate*v1*h1 + (1-gate)*v2*h2 - y
        r = residual / n
        a1 = r * gate * v1 * (1-h1*h1)
        a2 = r * (1-gate) * v2 * (1-h2*h2)
        ag = r * (v1*h1-v2*h2) * gate * (1-gate)
        gradient = np.r_[X.T @ r, r.sum(), X.T @ a1, a1.sum(),
                         np.sum(r*gate*h1), X.T @ a2, a2.sum(),
                         np.sum(r*(1-gate)*h2), X.T @ ag, ag.sum()]
        regularizer = alpha / n
        loss = .5 * np.mean(residual ** 2) + .5 * regularizer * np.sum(penalty * theta ** 2)
        gradient += regularizer * penalty * theta
        return float(loss), gradient

    theta, info = _solve(objective, initial, max_iter)
    beta, intercept, w1, b1, v1, w2, b2, v2, wg, bg = unpack(theta)
    return {"beta": beta, "intercept": float(intercept), "w1": w1,
            "b1": float(b1), "v1": float(v1), "w2": w2, "b2": float(b2),
            "v2": float(v2), "gate_weights": wg, "gate_bias": float(bg)}, info


class FinancialRegressor(RegressorMixin, BaseEstimator):
    """A fitted, train-scaled regressor with predictions in original bps units.

    ``convergence_warnings_`` and ``converged_`` expose solver status. A bounded
    CPU run may stop at its iteration limit; its finite fitted coefficients
    remain usable, but that status must not be described as convergence.
    """

    def __init__(self, kind: str = "ridge", seed: int = 17, max_iter: int = 120,
                 alpha: float = 1.0):
        self.kind = kind
        self.seed = seed
        self.max_iter = max_iter
        self.alpha = alpha

    def fit(self, X, y):
        if self.kind not in REGRESSOR_NAMES:
            raise ValueError(f"Unknown regressor {self.kind!r}; choose from {REGRESSOR_NAMES}.")
        if not isinstance(self.max_iter, (int, np.integer)) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer.")
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and strictly positive.")
        array = _matrix(X)
        target = _target(y, len(array))
        self.n_features_in_ = array.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self.feature_scaler_ = StandardScaler().fit(array)
        self.target_scaler_ = StandardScaler().fit(target[:, None])
        scaled_x = self.feature_scaler_.transform(array)
        scaled_y = self.target_scaler_.transform(target[:, None]).ravel()
        self.training_rows_ = len(array)
        self.convergence_warnings_ = []
        self.converged_ = True
        self.constant_target_ = bool(np.all(target == target[0]))
        self.constant_value_ = float(target[0])
        self.optimization_ = None
        if self.kind == "zero" or self.constant_target_:
            return self
        if self.kind == "ridge":
            self.estimator_ = Ridge(alpha=self.alpha).fit(scaled_x, scaled_y)
        elif self.kind == "mlp":
            self.estimator_ = MLPRegressor(
                hidden_layer_sizes=(6,), activation="tanh", solver="lbfgs",
                alpha=self.alpha, random_state=self.seed, max_iter=self.max_iter,
                max_fun=max(100, self.max_iter*8), tol=1e-6,
                early_stopping=False,
            )
            self.convergence_warnings_ = _record_fit(self.estimator_, scaled_x, scaled_y)
        elif self.kind in {"jump", "regime"}:
            trainer = _fit_jump if self.kind == "jump" else _fit_regime
            self.neural_, self.optimization_ = trainer(
                scaled_x, scaled_y, self.seed, self.max_iter, self.alpha,
            )
            if not self.optimization_["success"]:
                self.convergence_warnings_.append(self.optimization_["message"])
        elif self.kind == "pca_ridge":
            components = min(5, array.shape[1], len(array))
            self.encoder_ = PCA(n_components=components, svd_solver="full")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                latent = self.encoder_.fit_transform(scaled_x)
            self.convergence_warnings_ = [f"{w.category.__name__}: {w.message}" for w in caught]
            self.latent_scaler_ = StandardScaler().fit(latent)
            self.estimator_ = Ridge(alpha=self.alpha).fit(self.latent_scaler_.transform(latent), scaled_y)
        elif self.kind == "autoencoder_ridge":
            bottleneck = max(1, min(3, array.shape[1]//2))
            width = min(8, max(4, 2*bottleneck+2))
            self.encoder_ = MLPRegressor(
                hidden_layer_sizes=(width, bottleneck, width), activation="tanh",
                solver="lbfgs", alpha=self.alpha, random_state=self.seed,
                max_iter=self.max_iter, max_fun=max(100, self.max_iter*8),
                tol=1e-6, early_stopping=False,
            )
            self.convergence_warnings_ = _record_fit(self.encoder_, scaled_x, scaled_x)
            latent = self._autoencode(scaled_x)
            self.latent_scaler_ = StandardScaler().fit(latent)
            self.estimator_ = Ridge(alpha=self.alpha).fit(self.latent_scaler_.transform(latent), scaled_y)
            reconstruction = np.asarray(self.encoder_.predict(scaled_x)).reshape(scaled_x.shape)
            self.training_reconstruction_mse_ = float(np.mean((reconstruction-scaled_x)**2))
        elif self.kind == "rbf_ridge":
            rng = np.random.default_rng(self.seed)
            indices = rng.choice(len(array), size=min(16, len(array)), replace=False)
            self.rbf_centers_ = scaled_x[indices].copy()
            self.rbf_gamma_ = 1.0 / array.shape[1]
            latent = self._rbf(scaled_x)
            self.latent_scaler_ = StandardScaler().fit(latent)
            self.estimator_ = Ridge(alpha=self.alpha).fit(self.latent_scaler_.transform(latent), scaled_y)
        self.converged_ = not bool(self.convergence_warnings_)
        return self

    def _autoencode(self, scaled_x):
        hidden = np.tanh(scaled_x @ self.encoder_.coefs_[0] + self.encoder_.intercepts_[0])
        return np.tanh(hidden @ self.encoder_.coefs_[1] + self.encoder_.intercepts_[1])

    def _rbf(self, scaled_x):
        differences = scaled_x[:, None, :] - self.rbf_centers_[None, :, :]
        return np.exp(-self.rbf_gamma_*np.sum(differences**2, axis=2))

    def predict(self, X):
        check_is_fitted(self, "feature_scaler_")
        array = _matrix(X, self.n_features_in_)
        if hasattr(X, "columns") and hasattr(self, "feature_names_in_"):
            if list(X.columns) != list(self.feature_names_in_):
                raise ValueError("Prediction feature names/order differ from the fitted columns.")
        if self.kind == "zero":
            return np.zeros(len(array), dtype=float)
        if self.constant_target_:
            return np.full(len(array), self.constant_value_, dtype=float)
        z = self.feature_scaler_.transform(array)
        if self.kind == "jump":
            m = self.neural_
            y = np.tanh(z @ m["W"] + m["b"]) @ m["v"] + z @ m["beta"] + m["intercept"]
        elif self.kind == "regime":
            m = self.neural_
            gate = expit(z @ m["gate_weights"] + m["gate_bias"])
            h1 = np.tanh(z @ m["w1"] + m["b1"])
            h2 = np.tanh(z @ m["w2"] + m["b2"])
            y = z @ m["beta"] + m["intercept"] + gate*m["v1"]*h1 + (1-gate)*m["v2"]*h2
        elif self.kind in {"pca_ridge", "autoencoder_ridge", "rbf_ridge"}:
            if self.kind == "pca_ridge":
                latent = self.encoder_.transform(z)
            elif self.kind == "autoencoder_ridge":
                latent = self._autoencode(z)
            else:
                latent = self._rbf(z)
            y = self.estimator_.predict(self.latent_scaler_.transform(latent))
        else:
            y = self.estimator_.predict(z)
        result = self.target_scaler_.inverse_transform(np.asarray(y).reshape(-1, 1)).ravel()
        if not np.isfinite(result).all():
            raise ValueError("Prediction is outside a finite numerical domain.")
        return result


def make_regressor(name: str, seed: int = 17, max_iter: int = 120):
    """Construct an unfitted estimator; no data or test results are inspected."""
    if name not in REGRESSOR_NAMES:
        raise ValueError(f"Unknown regressor {name!r}; valid names: {', '.join(REGRESSOR_NAMES)}.")
    return FinancialRegressor(kind=name, seed=seed, max_iter=max_iter)


class DirectionClassifier(ClassifierMixin, BaseEstimator):
    """Logistic baseline with stable [nonpositive, positive] output columns."""

    def __init__(self, seed: int = 17):
        self.seed = seed

    def fit(self, X, y_return_bps):
        array = _matrix(X)
        target = _target(y_return_bps, len(array))
        self.n_features_in_ = array.shape[1]
        self.feature_scaler_ = StandardScaler().fit(array)
        self.classes_ = np.array([0, 1], dtype=int)
        labels = (target > 0).astype(int)
        self.positive_fraction_ = float(np.mean(labels))
        self.constant_class_ = int(labels[0]) if np.all(labels == labels[0]) else None
        self.convergence_warnings_ = []
        self.converged_ = True
        if self.constant_class_ is None:
            self.estimator_ = LogisticRegression(C=1.0, max_iter=300, random_state=self.seed)
            self.convergence_warnings_ = _record_fit(self.estimator_, self.feature_scaler_.transform(array), labels)
            self.converged_ = not bool(self.convergence_warnings_)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "feature_scaler_")
        array = _matrix(X, self.n_features_in_)
        if self.constant_class_ is not None:
            p_up = np.full(len(array), float(self.constant_class_))
            return np.column_stack([1-p_up, p_up])
        probabilities = self.estimator_.predict_proba(self.feature_scaler_.transform(array))
        if not np.isfinite(probabilities).all():
            raise ValueError("Direction probabilities are not finite.")
        return probabilities

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= .5).astype(int)


def fit_direction_classifier(X, y_return_bps, seed: int = 17):
    """Fit an uncalibrated logistic research baseline; zeros count as down."""
    return DirectionClassifier(seed=seed).fit(X, y_return_bps)


class AbsoluteReturnModel(RegressorMixin, BaseEstimator):
    """Positive expected-absolute-return estimate using a log1p ridge model.

    A training-residual smearing factor corrects log retransformation bias under
    the assumption that the residual distribution remains appropriate. This is
    an estimate of absolute bps for the label horizon, not annualized volatility
    or a calibrated risk bound. Exponent clipping only guards numerical overflow.
    """

    def __init__(self, seed: int = 17):
        self.seed = seed

    def fit(self, X, y_abs_bps):
        array = _matrix(X)
        target = _target(y_abs_bps, len(array))
        if np.any(target < 0):
            raise ValueError("Absolute-return targets must be nonnegative.")
        self.n_features_in_ = array.shape[1]
        transformed = np.log1p(target)
        self.model_ = make_regressor("ridge", seed=self.seed).fit(array, transformed)
        self.feature_scaler_ = self.model_.feature_scaler_
        self.target_scaler_ = self.model_.target_scaler_
        residual = transformed-self.model_.predict(array)
        self.smearing_factor_ = float(np.mean(np.exp(np.clip(residual, -30, 30))))
        self.convergence_warnings_ = self.model_.convergence_warnings_
        self.converged_ = self.model_.converged_
        return self

    def predict(self, X):
        check_is_fitted(self, "model_")
        log_prediction = self.model_.predict(X)
        result = np.exp(np.clip(log_prediction, -40, 40))*self.smearing_factor_-1
        return np.maximum(result, 1e-6)


def fit_volatility_model(X, y_abs_bps, seed: int = 17):
    return AbsoluteReturnModel(seed=seed).fit(X, y_abs_bps)


def trimmed_mean(predictions, trim_fraction: float = .2) -> np.ndarray:
    """Trim per-observation extremes of a predeclared model ensemble.

    For fewer than five models at the default fraction, floor(n_models*.2)
    trims zero models. This routine never selects members by test performance.
    """
    matrix = _matrix(predictions)
    if not np.isfinite(trim_fraction) or not 0 <= trim_fraction < .5:
        raise ValueError("trim_fraction must be finite and in [0, 0.5).")
    trim = int(np.floor(len(matrix)*trim_fraction))
    ordered = np.sort(matrix, axis=0)
    selected = ordered[trim:len(matrix)-trim] if trim else ordered
    result = np.mean(selected, axis=0)
    if not np.isfinite(result).all():
        raise ValueError("Ensemble arithmetic exceeded the finite numerical domain.")
    return result


def input_sensitivity(model, X, feature_names, top_n: int = 8) -> list[dict]:
    """Central finite-difference associations around the latest observation.

    Derivatives have units output-bps / raw-feature-unit. Ranking uses an
    approximately one-training-standard-deviation change so different feature
    units do not alone determine rank. This is local association, not causation.
    """
    matrix = _matrix(X)
    names = list(feature_names)
    if len(names) != matrix.shape[1]:
        raise ValueError("feature_names must match the number and order of columns.")
    if not isinstance(top_n, (int, np.integer)) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")
    latest = matrix[-1:].copy()
    scaler = getattr(model, "feature_scaler_", None)
    training_scale = np.asarray(getattr(scaler, "scale_", np.ones(matrix.shape[1])))
    if training_scale.shape != (matrix.shape[1],) or not np.isfinite(training_scale).all():
        raise ValueError("The fitted scaling domain does not match the supplied features.")
    rows = []
    for i, name in enumerate(names):
        scale = max(float(training_scale[i]), abs(float(latest[0, i])), 1e-4)
        perturbation = scale*1e-3
        plus, minus = latest.copy(), latest.copy()
        plus[0, i] += perturbation
        minus[0, i] -= perturbation
        if not np.isfinite(plus).all() or not np.isfinite(minus).all():
            raise ValueError(f"Feature {name!r} has no finite central-difference neighborhood.")
        values = np.asarray(model.predict(np.vstack([plus, minus])), dtype=float)
        if values.shape != (2,) or not np.isfinite(values).all():
            raise ValueError("Sensitivity requires finite one-dimensional regression predictions.")
        derivative = float((values[0]-values[1])/(2*perturbation))
        if not np.isfinite(derivative):
            raise ValueError("Sensitivity derivative is not finite.")
        rows.append((abs(derivative)*float(training_scale[i]), i,
                     {"feature": str(name), "derivative": derivative,
                      "perturbation": float(perturbation)}))
    rows.sort(key=lambda r: (-r[0], r[1]))
    return [item[2] for item in rows[:top_n]]
