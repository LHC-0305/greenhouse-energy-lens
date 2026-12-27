"""Interpretable Ridge driver attribution and model-based scenario simulation.

Two deliberately separated evaluations are maintained:
1. Honest out-of-sample evaluation (last 20% by time + time-series CV on training part).
2. Full-data refit used only for visual decomposition and scenario exploration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from greenhouse_lens.config import DRIVER_FEATURES, FEATURE_GROUPS
from greenhouse_lens.data.features import driver_frame


@dataclass(frozen=True)
class ScenarioDelta:
    """User-adjustable counterfactual inputs (associational, not causal effects)."""

    outdoor_temp_delta_c: float = 0.0
    solar_multiplier: float = 1.0
    wind_speed_delta_ms: float = 0.0
    target_temp_delta_c: float = 0.0
    ventilation_delta_pct: float = 0.0
    lighting_mode: str = "keep"  # keep | off | on


@dataclass
class AttributionResult:
    model: Pipeline
    feature_names: tuple[str, ...]
    raw_coefficients: pd.Series
    raw_intercept: float
    reference_values: pd.Series
    reference_prediction: float
    predictions: np.ndarray
    contributions: pd.DataFrame
    group_contributions: pd.DataFrame
    metrics: dict[str, float | int]
    permutation_importance: pd.DataFrame
    feature_bounds: pd.DataFrame
    heating_balance_temp: float
    cooling_balance_temp: float


@dataclass
class CounterfactualResult:
    hourly: pd.DataFrame
    summary: dict[str, float | int]
    ood_by_feature: pd.DataFrame


def _make_ridge_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=4.0)),
        ]
    )


def _unscale_linear_model(model: Pipeline) -> tuple[np.ndarray, float]:
    scaler: StandardScaler = model.named_steps["scaler"]
    reg: Ridge = model.named_steps["regressor"]
    coef_raw = reg.coef_ / scaler.scale_
    intercept_raw = float(reg.intercept_ - np.sum(coef_raw * scaler.mean_))
    return coef_raw, intercept_raw


def _group_permutation_importance(
    model: Pipeline,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    baseline_mae = float(mean_absolute_error(y_test, model.predict(x_test)))
    rows: list[dict[str, object]] = []
    for group_name, columns in FEATURE_GROUPS.items():
        deltas: list[float] = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(x_test))
            x_perm = x_test.copy()
            # Permute grouped columns with the same row permutation (keeps sin/cos in phase).
            x_perm.loc[:, columns] = x_test.iloc[perm][columns].to_numpy()
            perm_mae = float(mean_absolute_error(y_test, model.predict(x_perm)))
            deltas.append(perm_mae - baseline_mae)
        rows.append(
            {
                "group": group_name,
                "importance_mean_kwh": round(float(np.mean(deltas)), 4),
                "importance_std_kwh": round(float(np.std(deltas, ddof=1)), 4)
                if len(deltas) > 1
                else 0.0,
                "baseline_mae_kwh": round(baseline_mae, 4),
            }
        )
    return (
        pd.DataFrame(rows).sort_values("importance_mean_kwh", ascending=True).reset_index(drop=True)
    )


def fit_driver_attribution(
    df: pd.DataFrame,
    heating_balance_temp: float = 18.0,
    cooling_balance_temp: float = 24.0,
    test_fraction: float = 0.2,
    seed: int = 42,
) -> AttributionResult:
    """Fit additive Ridge decomposition with strict chronological holdout metrics."""
    if len(df) < 96:
        raise ValueError("归因模型至少需要 96 行连续小时数据（4 天）。")
    if not 0.1 <= test_fraction <= 0.35:
        raise ValueError("测试集比例须在 0.10 到 0.35 之间。")

    x_all = driver_frame(df, heating_balance_temp, cooling_balance_temp)
    y_all = df["energy_total_kwh"].to_numpy(dtype=float)
    n = len(df)
    n_test = min(max(24, int(n * test_fraction)), n - 48)
    split = n - n_test

    x_train, x_test = x_all.iloc[:split], x_all.iloc[split:]
    y_train, y_test = y_all[:split], y_all[split:]

    with threadpool_limits(limits=2):
        cv = TimeSeriesSplit(n_splits=5)
        cv_maes: list[float] = []
        for train_idx, val_idx in cv.split(x_train):
            fold_model = _make_ridge_pipeline()
            fold_model.fit(x_train.iloc[train_idx], y_train[train_idx])
            pred_val = fold_model.predict(x_train.iloc[val_idx])
            cv_maes.append(float(mean_absolute_error(y_train[val_idx], pred_val)))

        eval_model = _make_ridge_pipeline()
        eval_model.fit(x_train, y_train)
        train_pred = eval_model.predict(x_train)
        test_pred = eval_model.predict(x_test)
        perm_df = _group_permutation_importance(eval_model, x_test, y_test, n_repeats=10, seed=seed)

        # Refit on full series for final visual decomposition / scenario exploration.
        final_model = _make_ridge_pipeline()
        final_model.fit(x_all, y_all)
        predictions = final_model.predict(x_all)

    coef_raw, intercept_raw = _unscale_linear_model(final_model)

    ref_values = x_all.median(axis=0)
    reference_prediction = float(intercept_raw + np.sum(coef_raw * ref_values.to_numpy()))
    contributions = pd.DataFrame(
        (x_all.to_numpy() - ref_values.to_numpy()) * coef_raw[np.newaxis, :],
        columns=DRIVER_FEATURES,
        index=df.index,
    )
    group_contributions = pd.DataFrame(
        {group: contributions[cols].sum(axis=1) for group, cols in FEATURE_GROUPS.items()},
        index=df.index,
    )
    residuals = y_all - predictions

    metrics: dict[str, float | int] = {
        "train_r2": float(r2_score(y_train, train_pred)),
        "test_r2": float(r2_score(y_test, test_pred)),
        "train_mae_kwh": float(mean_absolute_error(y_train, train_pred)),
        "test_mae_kwh": float(mean_absolute_error(y_test, test_pred)),
        "test_rmse_kwh": float(np.sqrt(mean_squared_error(y_test, test_pred))),
        "cv_mae_mean_kwh": float(np.mean(cv_maes)),
        "cv_mae_std_kwh": float(np.std(cv_maes, ddof=1)),
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "test_start": str(pd.to_datetime(df["timestamp"]).iloc[split]),
        "full_fit_residual_mae_kwh": float(np.mean(np.abs(residuals))),
    }

    bounds = pd.DataFrame(
        {
            "feature": DRIVER_FEATURES,
            "min": [float(x_all[c].min()) for c in DRIVER_FEATURES],
            "max": [float(x_all[c].max()) for c in DRIVER_FEATURES],
        }
    )

    return AttributionResult(
        model=final_model,
        feature_names=tuple(DRIVER_FEATURES),
        raw_coefficients=pd.Series(coef_raw, index=DRIVER_FEATURES),
        raw_intercept=intercept_raw,
        reference_values=ref_values,
        reference_prediction=reference_prediction,
        predictions=predictions,
        contributions=contributions,
        group_contributions=group_contributions,
        metrics=metrics,
        permutation_importance=perm_df,
        feature_bounds=bounds,
        heating_balance_temp=float(heating_balance_temp),
        cooling_balance_temp=float(cooling_balance_temp),
    )


def build_decomposition_waterfall(
    result: AttributionResult,
    df: pd.DataFrame,
    positions: np.ndarray | list[int],
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Build exact additive bridge: reference -> model prediction -> observed actual."""
    pos = np.asarray(positions, dtype=int)
    if len(pos) == 0:
        raise ValueError("分解时段不能为空。")
    group_means = result.group_contributions.iloc[pos].mean(axis=0)
    ref = float(result.reference_prediction)
    model_mean = float(result.predictions[pos].mean())
    actual_mean = float(df["energy_total_kwh"].to_numpy(dtype=float)[pos].mean())
    residual_mean = actual_mean - model_mean

    labels = [
        "基准参考点预测",
        *list(group_means.index),
        "模型预测均值",
        "未解释残差均值",
        "实际观测均值",
    ]
    values = [ref, *group_means.to_list(), model_mean, residual_mean, actual_mean]
    measures = ["absolute", *(["relative"] * len(group_means)), "total", "relative", "total"]
    table = pd.DataFrame({"label": labels, "value_kwh": values, "measure": measures})
    summary = {
        "reference_prediction_kwh": ref,
        "model_prediction_kwh": model_mean,
        "actual_mean_kwh": actual_mean,
        "residual_mean_kwh": residual_mean,
        "driver_net_effect_kwh": float(group_means.sum()),
        "sample_hours": int(len(pos)),
    }
    return table, summary


def simulate_counterfactual(
    result: AttributionResult,
    df: pd.DataFrame,
    scenario: ScenarioDelta,
) -> CounterfactualResult:
    """Predict model response when selected inputs change and other model inputs stay fixed."""
    if scenario.lighting_mode not in {"keep", "off", "on"}:
        raise ValueError("lighting_mode 必须是 keep、off 或 on。")
    modified = df.copy().reset_index(drop=True)
    modified["outdoor_temp_c"] = modified["outdoor_temp_c"] + scenario.outdoor_temp_delta_c
    modified["solar_radiation_wm2"] = (
        modified["solar_radiation_wm2"] * scenario.solar_multiplier
    ).clip(lower=0.0, upper=1200.0)
    modified["wind_speed_ms"] = (modified["wind_speed_ms"] + scenario.wind_speed_delta_ms).clip(
        lower=0.0, upper=20.0
    )
    modified["target_temp_c"] = modified["target_temp_c"] + scenario.target_temp_delta_c
    modified["ventilation_rate_pct"] = (
        modified["ventilation_rate_pct"] + scenario.ventilation_delta_pct
    ).clip(0.0, 100.0)
    if scenario.lighting_mode == "off":
        modified["lighting_schedule"] = 0
    elif scenario.lighting_mode == "on":
        modified["lighting_schedule"] = 1

    x_base = driver_frame(df, result.heating_balance_temp, result.cooling_balance_temp).reset_index(
        drop=True
    )
    x_new = driver_frame(
        modified, result.heating_balance_temp, result.cooling_balance_temp
    ).reset_index(drop=True)

    pred_base = result.model.predict(x_base)
    pred_new = result.model.predict(x_new)
    delta = pred_new - pred_base

    ood_rows: list[dict[str, object]] = []
    outside_mask = np.zeros(len(modified), dtype=bool)
    bounds_map = result.feature_bounds.set_index("feature")
    for feature in DRIVER_FEATURES:
        lo = float(bounds_map.loc[feature, "min"])
        hi = float(bounds_map.loc[feature, "max"])
        out = (x_new[feature] < lo) | (x_new[feature] > hi)
        outside_mask |= out.to_numpy()
        ood_rows.append(
            {
                "feature": feature,
                "outside_share_pct": round(float(out.mean() * 100.0), 2),
                "train_min": round(lo, 3),
                "train_max": round(hi, 3),
                "scenario_min": round(float(x_new[feature].min()), 3),
                "scenario_max": round(float(x_new[feature].max()), 3),
            }
        )

    hourly = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(modified["timestamp"]).to_numpy(),
            "actual_baseline_kwh": df["energy_total_kwh"].to_numpy(dtype=float),
            "model_baseline_kwh": pred_base,
            "model_scenario_kwh": pred_new,
            "predicted_delta_kwh": delta,
            "outside_training_range": outside_mask,
        }
    )
    summary: dict[str, float | int] = {
        "baseline_actual_mean_kwh": float(hourly["actual_baseline_kwh"].mean()),
        "baseline_model_mean_kwh": float(pred_base.mean()),
        "scenario_model_mean_kwh": float(pred_new.mean()),
        "delta_mean_kwh_per_hour": float(delta.mean()),
        "delta_total_kwh_over_window": float(delta.sum()),
        "delta_pct_vs_model_baseline": float(delta.sum() / pred_base.sum() * 100.0)
        if pred_base.sum() > 1e-9
        else 0.0,
        "hours": int(len(modified)),
        "ood_hours": int(outside_mask.sum()),
        "ood_row_share_pct": float(outside_mask.mean() * 100.0),
    }
    return CounterfactualResult(
        hourly=hourly,
        summary=summary,
        ood_by_feature=pd.DataFrame(ood_rows).sort_values("outside_share_pct", ascending=False),
    )
