"""Optional bounded research diagnostics; never part of order execution.

Only pass an explicitly chosen training slice. These functions do not know a
test set and cannot protect a caller who passes future outcomes as training.
The main walk-forward routine does not invoke evolutionary optimization.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.special import ndtr, softmax
from sklearn.preprocessing import StandardScaler

from .models import _matrix, _target


def optimize_small_network(X, y, seed: int = 17, budget: int = 12) -> dict:
    """Compare bounded differential evolution with subsequent local refinement.

    The research model has two tanh neurons, at most four predeclared leading
    features, and at most the last 600 supplied training rows. ``budget`` is the
    maximum differential-evolution generations (1..40); population multiplier
    is four, local iterations at most 200. Bounds are [-3, 3] for every weight.
    The objective is training standardized MSE/2 plus L2, not future P&L.
    Return values, including coefficients and scalers, are JSON serializable.
    No optimizer is claimed to find a global optimum or establish an edge.
    """
    if not isinstance(budget, (int, np.integer)) or not 1 <= budget <= 40:
        raise ValueError("Evolution budget must be an integer from 1 to 40.")
    raw_x = _matrix(X)
    raw_y = _target(y, len(raw_x))
    if len(raw_x) < 8:
        raise ValueError("Evolution experiment requires at least eight training observations.")
    started = time.perf_counter()
    used_rows = min(600, len(raw_x))
    selected_features = list(range(min(4, raw_x.shape[1])))
    subset_x = raw_x[-used_rows:, selected_features]
    subset_y = raw_y[-used_rows:]
    x_scaler = StandardScaler().fit(subset_x)
    y_scaler = StandardScaler().fit(subset_y[:, None])
    z = x_scaler.transform(subset_x)
    target = y_scaler.transform(subset_y[:, None]).ravel()
    n, d = z.shape
    hidden = 2
    count = d*hidden + hidden + hidden + 1
    regularization = 1e-3
    penalty = np.ones(count)
    penalty[d*hidden:d*hidden+hidden] = 0
    penalty[-1] = 0

    def unpack(theta):
        W = theta[:d*hidden].reshape(d, hidden)
        b = theta[d*hidden:d*hidden+hidden]
        v = theta[d*hidden+hidden:-1]
        return W, b, v, theta[-1]

    def objective_gradient(theta):
        W, b, v, intercept = unpack(theta)
        h = np.tanh(z @ W + b)
        residual = h @ v + intercept - target
        r = residual/n
        a = r[:, None]*v*(1-h*h)
        gradient = np.r_[(z.T @ a).ravel(), a.sum(axis=0), h.T @ r, r.sum()]
        gradient += regularization*penalty*theta
        value = .5*np.mean(residual**2)+.5*regularization*np.sum(penalty*theta**2)
        return float(value), gradient

    bounds = [(-3., 3.)]*count
    evolved = differential_evolution(
        lambda theta: objective_gradient(theta)[0], bounds=bounds,
        maxiter=int(budget), popsize=4, seed=int(seed), polish=False,
        updating="immediate", workers=1, tol=1e-6, atol=1e-8,
    )
    refined = minimize(
        objective_gradient, evolved.x, method="L-BFGS-B", jac=True,
        bounds=bounds, options={"maxiter": min(200, max(20, 5*int(budget))),
                               "maxls": 20, "ftol": 1e-10},
    )
    # Preserve the better feasible training result if local refinement failed.
    use_local = bool(np.isfinite(refined.fun) and refined.fun <= evolved.fun)
    theta = refined.x if use_local else evolved.x
    value = float(refined.fun if use_local else evolved.fun)
    if not np.isfinite(theta).all() or not np.isfinite(value):
        raise RuntimeError("Evolutionary research experiment produced nonfinite results.")
    W, b, v, intercept = unpack(theta)
    prediction_z = np.tanh(z @ W + b) @ v + intercept
    prediction_bps = y_scaler.inverse_transform(prediction_z[:, None]).ravel()
    return {
        "experiment": "bounded_two_neuron_differential_evolution_then_lbfgsb",
        "objective_name": "training_standardized_mse_half_plus_l2",
        "objective": value,
        "de_objective": float(evolved.fun),
        "local_objective": float(refined.fun),
        "used_local_refinement": use_local,
        "de_converged": bool(evolved.success),
        "de_message": str(evolved.message),
        "local_converged": bool(refined.success),
        "local_message": str(refined.message),
        "training_rmse_bps": float(np.sqrt(np.mean((prediction_bps-subset_y)**2))),
        "zero_baseline_training_rmse_bps": float(np.sqrt(np.mean(subset_y**2))),
        "elapsed_seconds": float(time.perf_counter()-started),
        "settings": {
            "seed": int(seed), "generations_max": int(budget), "population_multiplier": 4,
            "population_members": int(4*count), "hidden_neurons": hidden,
            "coefficient_count": count, "coefficient_bounds": [-3., 3.],
            "l2": regularization, "supplied_training_rows": len(raw_x),
            "used_training_rows": used_rows, "row_selection": "last supplied training rows",
            "feature_indices": selected_features, "max_features": 4,
            "de_function_evaluations": int(evolved.nfev),
            "local_function_evaluations": int(refined.nfev),
            "local_iterations_max": min(200, max(20, 5*int(budget))),
        },
        "fitted_state": {
            "feature_mean": x_scaler.mean_.tolist(),
            "feature_scale": x_scaler.scale_.tolist(),
            "target_mean_bps": float(y_scaler.mean_[0]),
            "target_scale_bps": float(y_scaler.scale_[0]),
            "hidden_weights": W.tolist(), "hidden_bias": b.tolist(),
            "output_weights": v.tolist(), "output_bias": float(intercept),
        },
        "limitations": [
            "Training-slice experiment only; no held-out performance is established.",
            "Budget-limited differential evolution does not guarantee a global optimum.",
            "Only the first four supplied features and latest 600 training rows are used.",
            "This model does not execute trades and is not used to choose the walk-forward ensemble.",
        ],
    }


def garch_forecast(returns_bps) -> dict:
    """Fit a small Gaussian GARCH(1,1) diagnostic on the supplied history.

    A sample mean is removed before fitting the conditional variance. Omega is
    positive and alpha+beta is constrained below .995. The output concerns the
    next observation at the input sampling frequency; it is not annualized.
    Expected absolute return uses the folded-normal formula with sample mean.
    This is a Gaussian assumption, not a calibrated tail or crisis forecast.
    """
    r = np.asarray(returns_bps, dtype=float)
    if r.ndim != 1 or not np.isfinite(r).all():
        raise ValueError("GARCH requires a one-dimensional finite return history in bps.")
    if len(r) < 30:
        return {"available": False, "reason": "At least 30 training returns are required."}
    if np.all(r == r[0]):
        return {
            "available": False,
            "reason": "A constant return history does not identify GARCH variance dynamics.",
        }
    mean = float(np.mean(r))
    # Dimensionless optimization keeps tiny/large bps scales numerically stable.
    scale = float(np.std(r, ddof=0))
    e = (r-mean)/scale
    e2 = e**2

    def parameters(theta):
        fractions = softmax(np.r_[theta[1:3], 0.])
        return np.exp(theta[0]), .995*fractions[0], .995*fractions[1]

    def variance_path(theta):
        omega, alpha, beta = parameters(theta)
        variance = np.empty(len(e))
        variance[0] = 1.0
        for i in range(1, len(e)):
            variance[i] = omega + alpha*e2[i-1] + beta*variance[i-1]
        return variance

    def likelihood(theta):
        omega, alpha, beta = parameters(theta)
        fractions = softmax(np.r_[theta[1:3], 0.])
        domega = np.array([omega, 0., 0.])
        dalpha = np.array([0., alpha*(1-fractions[0]), -alpha*fractions[1]])
        dbeta = np.array([0., -beta*fractions[0], beta*(1-fractions[1])])
        variance = np.empty(len(e))
        derivative = np.zeros((len(e), 3))
        variance[0] = 1.0
        for i in range(1, len(e)):
            variance[i] = omega+alpha*e2[i-1]+beta*variance[i-1]
            derivative[i] = (domega+dalpha*e2[i-1]+dbeta*variance[i-1]
                             + beta*derivative[i-1])
        if not np.isfinite(variance).all() or np.any(variance <= 0):
            return 1e100, np.zeros(3)
        value = float(.5*np.mean(np.log(2*np.pi)+np.log(variance)+e2/variance))
        factor = .5*(1/variance-e2/variance**2)
        gradient = np.mean(factor[:, None]*derivative, axis=0)
        return value, gradient

    # alpha=.08, beta=.88, slack=.035 on the scaled .995 simplex.
    initial = np.array([np.log(.04), np.log(.08/.035), np.log(.88/.035)])
    result = minimize(
        likelihood, initial, method="L-BFGS-B", jac=True,
        bounds=[(-15., 3.), (-12., 12.), (-12., 12.)],
        options={"maxiter": 120, "ftol": 1e-10, "maxls": 20},
    )
    if not np.isfinite(result.x).all() or not np.isfinite(result.fun):
        return {"available": False, "reason": "GARCH fitting did not produce finite parameters."}
    omega, alpha, beta = parameters(result.x)
    variance = variance_path(result.x)
    next_variance = float((omega + alpha*e2[-1] + beta*variance[-1])*scale**2)
    sigma = float(np.sqrt(next_variance))
    z = mean/sigma
    expected_abs = float(sigma*np.sqrt(2/np.pi)*np.exp(-.5*z*z)+mean*(2*ndtr(z)-1))
    return {
        "available": True, "model": "Gaussian GARCH(1,1), sample mean removed",
        "training_observations": int(len(r)), "mean_bps": mean,
        "omega_bps_squared": float(omega*scale**2), "alpha": float(alpha),
        "beta": float(beta), "persistence": float(alpha+beta),
        "sigma_next_bps": sigma, "expected_abs_next_bps": expected_abs,
        "converged": bool(result.success), "message": str(result.message),
        "iterations": int(result.nit), "standardized_average_nll": float(result.fun),
        "assumption": "Conditional Gaussian innovations; next supplied sampling interval, not annualized.",
        "limitations": "No tail calibration, no prediction guarantee, and no future/test outcomes may be used in fitting.",
    }
