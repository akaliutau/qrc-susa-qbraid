from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from qrc.metrics import qlike_loss
from qrc.readouts import fit_scaled_ridge

from .base import ExperimentModel, ModelContext, ModelOutput
from .common import DEFAULT_ALPHAS, build_anchor, choose_candidate, stable_seed, validation_metrics
from .registry import register_model

EPS = 1e-12

DEFAULT_ESN_GRID = [
    {
        "units": 32,
        "spectral_radius": 0.70,
        "leak_rate": 0.30,
        "input_scale": 0.50,
        "bias_scale": 0.10,
        "alpha": 1.0,
    },
    {
        "units": 64,
        "spectral_radius": 0.90,
        "leak_rate": 0.50,
        "input_scale": 0.50,
        "bias_scale": 0.10,
        "alpha": 1.0,
    },
    {
        "units": 64,
        "spectral_radius": 0.99,
        "leak_rate": 0.20,
        "input_scale": 0.30,
        "bias_scale": 0.10,
        "alpha": 10.0,
    },
]

DEFAULT_LSTM_GRID = [
    {
        "hidden_size": 16,
        "num_layers": 1,
        "dropout": 0.0,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "max_epochs": 80,
        "patience": 10,
        "gradient_clip": 1.0,
        "loss": "mse_log",
    },
    {
        "hidden_size": 32,
        "num_layers": 1,
        "dropout": 0.0,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "max_epochs": 80,
        "patience": 10,
        "gradient_clip": 1.0,
        "loss": "mse_log",
    },
]


@dataclass(frozen=True)
class GarchFit:
    mean: float
    omega: float
    alpha: float
    beta: float
    return_scale: float
    success: bool
    objective: float
    iterations: int

    @property
    def persistence(self) -> float:
        return float(self.alpha + self.beta)


def _softmax3(first: float, second: float) -> np.ndarray:
    logits = np.asarray([first, second, 0.0], dtype=float)
    logits -= logits.max()
    weights = np.exp(logits)
    return weights / weights.sum()


def _garch_parameters(theta: np.ndarray) -> tuple[float, float, float]:
    omega = float(np.exp(np.clip(theta[0], -30.0, 30.0)))
    weights = _softmax3(float(theta[1]), float(theta[2]))
    alpha = float(0.999 * weights[0])
    beta = float(0.999 * weights[1])
    return omega, alpha, beta


def _garch_initial_theta(variance: float, alpha: float, beta: float) -> np.ndarray:
    persistence = min(alpha + beta, 0.995)
    alpha *= persistence / max(alpha + beta, EPS)
    beta *= persistence / max(alpha + beta, EPS)
    slack = max(0.999 - alpha - beta, 1e-6)
    omega = max((1.0 - alpha - beta) * variance, 1e-8)
    return np.asarray(
        [math.log(omega), math.log(alpha / slack), math.log(beta / slack)],
        dtype=float,
    )


def _garch_filter(
    scaled_returns: np.ndarray,
    *,
    mean: float,
    omega: float,
    alpha: float,
    beta: float,
) -> np.ndarray:
    returns = np.asarray(scaled_returns, dtype=float)
    residual = returns - float(mean)
    unconditional = omega / max(1.0 - alpha - beta, 1e-6)
    initial = max(float(np.var(residual)), unconditional, 1e-8)
    variance = np.empty(len(returns), dtype=float)
    variance[0] = initial
    for pos in range(1, len(returns)):
        variance[pos] = (
            omega + alpha * residual[pos - 1] ** 2 + beta * variance[pos - 1]
        )
        variance[pos] = max(float(variance[pos]), 1e-10)
    return variance


def fit_garch11(
    returns: np.ndarray,
    *,
    mean_mode: str = "constant",
    return_scale: float = 100.0,
    max_iter: int = 400,
) -> GarchFit:
    raw = np.asarray(returns, dtype=float).reshape(-1)
    raw = raw[np.isfinite(raw)]
    if len(raw) < 40:
        raise ValueError(f"GARCH requires at least 40 finite returns; received {len(raw)}")
    if return_scale <= 0:
        raise ValueError("return_scale must be positive")
    scaled = raw * float(return_scale)
    if mean_mode == "zero":
        mean = 0.0
    elif mean_mode == "constant":
        mean = float(np.mean(scaled))
    else:
        raise ValueError("mean_mode must be 'zero' or 'constant'")
    centered = scaled - mean
    sample_variance = max(float(np.var(centered)), 1e-6)

    def objective(theta: np.ndarray) -> float:
        omega, alpha, beta = _garch_parameters(theta)
        variance = _garch_filter(
            scaled,
            mean=mean,
            omega=omega,
            alpha=alpha,
            beta=beta,
        )
        value = 0.5 * np.mean(np.log(variance) + centered**2 / variance)
        return float(value) if np.isfinite(value) else 1e20

    starts = [(0.05, 0.90), (0.10, 0.80), (0.15, 0.70)]
    results = [
        minimize(
            objective,
            _garch_initial_theta(sample_variance, alpha, beta),
            method="L-BFGS-B",
            bounds=[(-30.0, 20.0), (-12.0, 12.0), (-12.0, 12.0)],
            options={"maxiter": int(max_iter), "ftol": 1e-10},
        )
        for alpha, beta in starts
    ]
    finite = [result for result in results if np.isfinite(result.fun)]
    if not finite:
        raise RuntimeError("GARCH optimization produced no finite solution")
    best = min(finite, key=lambda result: float(result.fun))
    omega, alpha, beta = _garch_parameters(np.asarray(best.x, dtype=float))
    return GarchFit(
        mean=mean,
        omega=omega,
        alpha=alpha,
        beta=beta,
        return_scale=float(return_scale),
        success=bool(best.success),
        objective=float(best.fun),
        iterations=int(getattr(best, "nit", 0)),
    )


def _garch_horizon_mean(
    *,
    current_return: float,
    current_variance: float,
    fit: GarchFit,
    horizon: int,
) -> float:
    residual = current_return * fit.return_scale - fit.mean
    next_variance = fit.omega + fit.alpha * residual**2 + fit.beta * current_variance
    forecasts = [max(float(next_variance), 1e-10)]
    persistence = fit.persistence
    for _ in range(1, int(horizon)):
        forecasts.append(max(float(fit.omega + persistence * forecasts[-1]), 1e-10))
    return float(np.mean(forecasts) / fit.return_scale**2)


def _fit_and_predict_garch(
    context: ModelContext,
    *,
    fit_indices: np.ndarray,
    predict_indices: np.ndarray,
    mean_mode: str,
    return_scale: float,
    max_iter: int,
) -> tuple[GarchFit, np.ndarray]:
    dataset = context.dataset
    if len(dataset.daily_log_returns) == 0 or len(dataset.origin_positions) != dataset.n:
        raise ValueError(
            "The GARCH baseline requires daily_log_returns and origin_positions from "
            "load_dataset(). Rebuild or reload the dataset with the current loader."
        )
    fit_indices = np.asarray(fit_indices, dtype=int)
    predict_indices = np.asarray(predict_indices, dtype=int)
    first_origin = int(dataset.origin_positions[fit_indices[0]])
    fit_end = min(
        len(dataset.daily_log_returns) - 1,
        int(dataset.origin_positions[fit_indices[-1]]) + int(dataset.horizon),
    )
    predict_end = int(dataset.origin_positions[predict_indices[-1]])
    history_start = max(0, first_origin - dataset.sequence_length + 1)

    fit_returns = dataset.daily_log_returns[history_start : fit_end + 1]
    fit = fit_garch11(
        fit_returns,
        mean_mode=mean_mode,
        return_scale=return_scale,
        max_iter=max_iter,
    )
    history_end = max(fit_end, predict_end)
    history = dataset.daily_log_returns[history_start : history_end + 1]
    conditional_variance = _garch_filter(
        history * fit.return_scale,
        mean=fit.mean,
        omega=fit.omega,
        alpha=fit.alpha,
        beta=fit.beta,
    )
    predictions = []
    for row in predict_indices:
        origin = int(dataset.origin_positions[row])
        local = origin - history_start
        forecast = _garch_horizon_mean(
            current_return=float(history[local]),
            current_variance=float(conditional_variance[local]),
            fit=fit,
            horizon=dataset.horizon,
        )
        predictions.append(math.log(max(forecast, EPS)))
    return fit, np.asarray(predictions, dtype=float)


@register_model("garch")
class GarchModel(ExperimentModel):
    """Gaussian-QMLE GARCH(1,1) with sequential horizon variance forecasts."""

    def run(self, context: ModelContext, params: dict[str, Any]) -> ModelOutput:
        dataset, fold = context.dataset, context.fold
        anchor = build_anchor(context, alphas=params.get("anchor_alphas", DEFAULT_ALPHAS))
        mean_mode = str(params.get("mean", "constant"))
        return_scale = float(params.get("return_scale", 100.0))
        max_iter = int(params.get("max_iter", 400))
        started = time.perf_counter()

        validation_fit, validation_prediction = _fit_and_predict_garch(
            context,
            fit_indices=fold.train_idx,
            predict_indices=fold.val_idx,
            mean_mode=mean_mode,
            return_scale=return_scale,
            max_iter=max_iter,
        )
        metrics = validation_metrics(
            context,
            validation_prediction,
            anchor.validation_prediction,
            feature_dim=3,
        )
        final_fit, test_prediction = _fit_and_predict_garch(
            context,
            fit_indices=fold.refit_idx,
            predict_indices=fold.test_idx,
            mean_mode=mean_mode,
            return_scale=return_scale,
            max_iter=max_iter,
        )
        elapsed = time.perf_counter() - started
        return ModelOutput(
            selected_config={
                "order": [1, 1],
                "distribution": "gaussian",
                "mean": mean_mode,
                "return_scale": return_scale,
                "validation_fit": asdict(validation_fit),
                "refit": asdict(final_fit),
            },
            validation_prediction=validation_prediction,
            test_prediction=test_prediction,
            anchor_validation_prediction=anchor.validation_prediction,
            anchor_test_prediction=anchor.test_prediction,
            validation_metrics=metrics,
            feature_dim=3,
            fit_seconds=anchor.fit_seconds + elapsed,
            resources={
                "model_family": "econometric_volatility",
                "specification": "GARCH(1,1)-Gaussian-QMLE",
                "anchor_alpha": anchor.alpha,
            },
        )


@dataclass(frozen=True)
class ESNState:
    x_mean: float
    x_std: float
    input_weights: np.ndarray
    recurrent_weights: np.ndarray
    bias: np.ndarray
    leak_rate: float

    @property
    def units(self) -> int:
        return int(self.recurrent_weights.shape[0])

    def transform(self, sequences: np.ndarray) -> np.ndarray:
        x = (np.asarray(sequences, dtype=float) - self.x_mean) / self.x_std
        state = np.zeros((len(x), self.units), dtype=float)
        temporal: list[np.ndarray] = []
        for time_pos in range(x.shape[1]):
            drive = np.outer(x[:, time_pos], self.input_weights) + self.bias
            proposal = np.tanh(state @ self.recurrent_weights.T + drive)
            state = (1.0 - self.leak_rate) * state + self.leak_rate * proposal
            temporal.append(state.copy())
        stacked = np.stack(temporal, axis=1)
        return np.column_stack(
            [stacked[:, -1, :], stacked.mean(axis=1), stacked.std(axis=1)]
        )


def fit_esn_state(
    sequences: np.ndarray,
    *,
    units: int,
    spectral_radius: float,
    leak_rate: float,
    input_scale: float,
    bias_scale: float,
    seed: int,
) -> ESNState:
    if units < 2:
        raise ValueError("ESN units must be at least 2")
    if not 0.0 < leak_rate <= 1.0:
        raise ValueError("ESN leak_rate must be in (0, 1]")
    if spectral_radius <= 0:
        raise ValueError("ESN spectral_radius must be positive")
    x = np.asarray(sequences, dtype=float)
    rng = np.random.default_rng(int(seed))
    recurrent = rng.normal(0.0, 1.0 / math.sqrt(units), size=(units, units))
    observed_radius = max(float(np.max(np.abs(np.linalg.eigvals(recurrent)))), 1e-8)
    recurrent *= float(spectral_radius) / observed_radius
    return ESNState(
        x_mean=float(np.mean(x)),
        x_std=float(max(np.std(x), 1e-6)),
        input_weights=rng.uniform(-input_scale, input_scale, size=units),
        recurrent_weights=recurrent,
        bias=rng.uniform(-bias_scale, bias_scale, size=units),
        leak_rate=float(leak_rate),
    )


def _fit_esn_candidate(
    context: ModelContext,
    cfg: dict[str, Any],
    fit_indices: np.ndarray,
):
    dataset = context.dataset
    seed = stable_seed(context.config.seed, f"esn-{cfg}")
    state = fit_esn_state(
        dataset.X_raw[fit_indices],
        units=int(cfg["units"]),
        spectral_radius=float(cfg["spectral_radius"]),
        leak_rate=float(cfg["leak_rate"]),
        input_scale=float(cfg["input_scale"]),
        bias_scale=float(cfg.get("bias_scale", 0.10)),
        seed=seed,
    )
    features = state.transform(dataset.X_raw[fit_indices])
    readout = fit_scaled_ridge(
        features,
        dataset.y_log[fit_indices],
        alpha=float(cfg["alpha"]),
    )
    return state, readout


@register_model("esn")
class ESNModel(ExperimentModel):
    """Echo State Network with a fixed random reservoir and ridge readout."""

    def run(self, context: ModelContext, params: dict[str, Any]) -> ModelOutput:
        dataset, fold = context.dataset, context.fold
        anchor = build_anchor(context, alphas=params.get("anchor_alphas", DEFAULT_ALPHAS))
        grid = [dict(item) for item in params.get("grid", DEFAULT_ESN_GRID)]
        candidates: list[dict[str, Any]] = []
        started = time.perf_counter()

        for cfg in grid:
            state, readout = _fit_esn_candidate(context, cfg, fold.train_idx)
            prediction = readout.predict(state.transform(dataset.X_raw[fold.val_idx]))
            feature_dim = 3 * state.units
            metrics = validation_metrics(
                context,
                prediction,
                anchor.validation_prediction,
                feature_dim,
            )
            candidates.append(
                {
                    "cfg": cfg,
                    "prediction": prediction,
                    "validation_metrics": metrics,
                    "feature_dim": feature_dim,
                }
            )
        best = choose_candidate(candidates)
        selected = dict(best["cfg"])
        state, readout = _fit_esn_candidate(context, selected, fold.refit_idx)
        test_prediction = readout.predict(state.transform(dataset.X_raw[fold.test_idx]))
        elapsed = time.perf_counter() - started
        return ModelOutput(
            selected_config=selected,
            validation_prediction=best["prediction"],
            test_prediction=test_prediction,
            anchor_validation_prediction=anchor.validation_prediction,
            anchor_test_prediction=anchor.test_prediction,
            validation_metrics=best["validation_metrics"],
            feature_dim=3 * state.units,
            fit_seconds=anchor.fit_seconds + elapsed,
            resources={
                "model_family": "echo_state_network",
                "reservoir_trainable": False,
                "readout": "ridge",
                "anchor_alpha": anchor.alpha,
            },
        )


def _require_torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError(
            "The 'lstm' baseline requires PyTorch. Install the project LSTM extra "
            "or install a CPU build of torch."
        ) from exc
    return torch, nn


def _make_lstm_module(nn: Any, cfg: dict[str, Any]):
    class LSTMRegressor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            hidden_size = int(cfg["hidden_size"])
            num_layers = int(cfg.get("num_layers", 1))
            dropout = float(cfg.get("dropout", 0.0)) if num_layers > 1 else 0.0
            self.lstm = nn.LSTM(
                input_size=1,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=dropout,
                batch_first=True,
            )
            self.readout = nn.Linear(hidden_size, 1)

        def forward(self, values):
            output, _ = self.lstm(values)
            return self.readout(output[:, -1, :]).squeeze(-1)

    return LSTMRegressor()


def _lstm_loss(
    torch: Any,
    prediction_scaled,
    target_scaled,
    target_var,
    loss_name: str,
    y_mean: float,
    y_std: float,
):
    if loss_name == "mse_log":
        return torch.mean((prediction_scaled - target_scaled) ** 2)
    if loss_name == "qlike":
        pred_log = torch.clamp(prediction_scaled * y_std + y_mean, -30.0, 20.0)
        return torch.mean(pred_log + target_var * torch.exp(-pred_log))
    raise ValueError("LSTM loss must be 'mse_log' or 'qlike'")


@dataclass
class LSTMTrainingResult:
    model: Any
    x_mean: float
    x_std: float
    y_mean: float
    y_std: float
    clip_log: tuple[float, float]
    best_epoch: int
    best_validation_qlike: float | None
    parameter_count: int
    torch_version: str

    def predict(self, sequences: np.ndarray) -> np.ndarray:
        torch, _ = _require_torch()
        x = (np.asarray(sequences, dtype=np.float32) - self.x_mean) / self.x_std
        tensor = torch.as_tensor(x[:, :, None], dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            prediction = self.model(tensor).cpu().numpy()
        prediction = np.asarray(prediction, dtype=float) * self.y_std + self.y_mean
        return np.clip(prediction, *self.clip_log)


def _fit_lstm(
    *,
    x_fit: np.ndarray,
    y_fit_log: np.ndarray,
    y_fit_var: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
    x_validation: np.ndarray | None = None,
    y_validation_var: np.ndarray | None = None,
    fixed_epochs: int | None = None,
) -> LSTMTrainingResult:
    torch, nn = _require_torch()
    torch.manual_seed(int(seed))
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)

    x_fit = np.asarray(x_fit, dtype=np.float32)
    y_fit_log = np.asarray(y_fit_log, dtype=np.float32)
    y_fit_var = np.asarray(y_fit_var, dtype=np.float32)
    x_mean = float(np.mean(x_fit))
    x_std = float(max(np.std(x_fit), 1e-6))
    y_mean = float(np.mean(y_fit_log))
    y_std = float(max(np.std(y_fit_log), 1e-6))
    x_tensor = torch.as_tensor(((x_fit - x_mean) / x_std)[:, :, None])
    y_log_tensor = torch.as_tensor((y_fit_log - y_mean) / y_std)
    y_var_tensor = torch.as_tensor(y_fit_var)

    model = _make_lstm_module(nn, cfg)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg.get("learning_rate", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 0.0)),
    )
    max_epochs = int(fixed_epochs or cfg.get("max_epochs", 80))
    patience = int(cfg.get("patience", 10))
    gradient_clip = float(cfg.get("gradient_clip", 1.0))
    loss_name = str(cfg.get("loss", "mse_log"))
    has_validation = x_validation is not None and y_validation_var is not None
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 1
    best_qlike = float("inf") if has_validation else None
    stale_epochs = 0

    validation_tensor = None
    if has_validation:
        validation = (np.asarray(x_validation, dtype=np.float32) - x_mean) / x_std
        validation_tensor = torch.as_tensor(validation[:, :, None])

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x_tensor)
        loss = _lstm_loss(
            torch,
            prediction,
            y_log_tensor,
            y_var_tensor,
            loss_name,
            y_mean,
            y_std,
        )
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("LSTM training produced a non-finite loss")
        loss.backward()
        if gradient_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()

        if has_validation:
            assert validation_tensor is not None and y_validation_var is not None
            model.eval()
            with torch.no_grad():
                val_prediction = model(validation_tensor).cpu().numpy()
            val_prediction = np.asarray(val_prediction, dtype=float) * y_std + y_mean
            score = float(
                qlike_loss(
                    np.asarray(y_validation_var, dtype=float),
                    np.exp(np.clip(val_prediction, -30.0, 20.0)),
                ).mean()
            )
            if score < float(best_qlike) - 1e-8:
                best_qlike = score
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break
        else:
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    lo, hi = np.quantile(np.asarray(y_fit_log, dtype=float), [0.001, 0.999])
    parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
    return LSTMTrainingResult(
        model=model,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        clip_log=(float(lo - 1.0), float(hi + 1.0)),
        best_epoch=int(best_epoch),
        best_validation_qlike=(None if best_qlike is None else float(best_qlike)),
        parameter_count=parameter_count,
        torch_version=str(torch.__version__),
    )


@register_model("lstm")
class LSTMModel(ExperimentModel):
    """Small one-directional LSTM selected by chronological validation QLIKE."""

    def run(self, context: ModelContext, params: dict[str, Any]) -> ModelOutput:
        dataset, fold = context.dataset, context.fold
        anchor = build_anchor(context, alphas=params.get("anchor_alphas", DEFAULT_ALPHAS))
        grid = [dict(item) for item in params.get("grid", DEFAULT_LSTM_GRID)]
        candidates: list[dict[str, Any]] = []
        started = time.perf_counter()

        for candidate_no, cfg in enumerate(grid):
            training = _fit_lstm(
                x_fit=dataset.X_raw[fold.train_idx],
                y_fit_log=dataset.y_log[fold.train_idx],
                y_fit_var=dataset.y_var[fold.train_idx],
                x_validation=dataset.X_raw[fold.val_idx],
                y_validation_var=dataset.y_var[fold.val_idx],
                cfg=cfg,
                seed=stable_seed(context.config.seed, f"lstm-{candidate_no}-{cfg}"),
            )
            prediction = training.predict(dataset.X_raw[fold.val_idx])
            metrics = validation_metrics(
                context,
                prediction,
                anchor.validation_prediction,
                feature_dim=int(cfg["hidden_size"]),
            )
            candidates.append(
                {
                    "cfg": {**cfg, "selected_epochs": training.best_epoch},
                    "prediction": prediction,
                    "validation_metrics": metrics,
                    "feature_dim": int(cfg["hidden_size"]),
                    "parameter_count": training.parameter_count,
                    "torch_version": training.torch_version,
                }
            )
        best = choose_candidate(candidates)
        selected = dict(best["cfg"])
        final = _fit_lstm(
            x_fit=dataset.X_raw[fold.refit_idx],
            y_fit_log=dataset.y_log[fold.refit_idx],
            y_fit_var=dataset.y_var[fold.refit_idx],
            cfg=selected,
            seed=stable_seed(context.config.seed, f"lstm-refit-{selected}"),
            fixed_epochs=int(selected["selected_epochs"]),
        )
        test_prediction = final.predict(dataset.X_raw[fold.test_idx])
        elapsed = time.perf_counter() - started
        return ModelOutput(
            selected_config=selected,
            validation_prediction=best["prediction"],
            test_prediction=test_prediction,
            anchor_validation_prediction=anchor.validation_prediction,
            anchor_test_prediction=anchor.test_prediction,
            validation_metrics=best["validation_metrics"],
            feature_dim=int(selected["hidden_size"]),
            fit_seconds=anchor.fit_seconds + elapsed,
            resources={
                "model_family": "lstm",
                "framework": "pytorch",
                "torch_version": final.torch_version,
                "parameter_count": final.parameter_count,
                "anchor_alpha": anchor.alpha,
            },
        )
