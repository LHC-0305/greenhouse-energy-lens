"""Generic anomaly detectors with explicit feature whitelists and voting fusion.

Methods:
1. Domain rule thresholds (off-schedule lighting, adverse ventilation, post-grace temperature deviation).
2. Absolute-error histogram gradient boosting expectation + rolling median / global MAD residual score
   and a meter flatline check.
3. Isolation Forest on observable variables plus the model residual as context.

Synthetic ground-truth labels are read strictly after predictions to compute metrics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest
from threadpoolctl import threadpool_limits

from greenhouse_lens.config import (
    ANOMALY_IF_FEATURES,
    ANOMALY_TYPE_LABELS,
    EXPECTED_BASELINE_FEATURES,
    FUSION_STRATEGIES,
    GROUND_TRUTH_COLUMNS,
    METHOD_COLUMNS,
)
from greenhouse_lens.data.features import add_derived_features, anomaly_if_frame


@dataclass(frozen=True)
class DetectorConfig:
    strategy: str = "vote"
    contamination: float = 0.04
    residual_z_threshold: float = 3.5
    residual_window_hours: int = 168
    residual_min_periods: int = 48
    flatline_window_hours: int = 3
    flatline_std_kwh: float = 0.05
    random_state: int = 42
    heating_balance_temp: float = 18.0
    cooling_balance_temp: float = 24.0
    area_m2: float = 1000.0

    def __post_init__(self) -> None:
        if self.strategy not in FUSION_STRATEGIES:
            raise ValueError(f"未知融合策略：{self.strategy}")
        if not 0.005 <= self.contamination <= 0.5:
            raise ValueError("孤立森林污染率必须在 0.005 到 0.5 之间。")
        if self.residual_z_threshold <= 0:
            raise ValueError("残差 Z 阈值必须为正数。")


@dataclass(frozen=True)
class RuleThresholds:
    lighting_off_kw_per_1000m2: float = 8.0
    vent_open_pct: float = 75.0
    vent_weather_delta_c: float = 4.0
    vent_indoor_deviation_c: float = 1.2
    temp_deviation_c: float = 2.0
    setpoint_grace_hours: float = 2.0


@dataclass
class DetectionResult:
    data: pd.DataFrame
    config: DetectorConfig
    thresholds: RuleThresholds
    metrics: pd.DataFrame
    type_metrics: pd.DataFrame
    has_ground_truth: bool
    model_features_snapshot: dict[str, list[str]]

    def config_snapshot(self) -> dict[str, object]:
        return {"config": asdict(self.config), "thresholds": asdict(self.thresholds)}


def _safe_ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def _binary_metrics(flags: np.ndarray, truth: np.ndarray) -> dict[str, float | int]:
    flags = flags.astype(bool)
    truth = truth.astype(bool)
    tp = int(np.sum(flags & truth))
    fp = int(np.sum(flags & ~truth))
    fn = int(np.sum(~flags & truth))
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = _safe_ratio(2 * precision * recall, precision + recall)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "flagged_hours": int(flags.sum()),
    }


def _rule_detector(
    derived: pd.DataFrame, thresholds: RuleThresholds, area_m2: float
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    light_limit_kw = thresholds.lighting_off_kw_per_1000m2 * (float(area_m2) / 1000.0)
    is_off_schedule = derived["is_lighting_schedule"].to_numpy() < 0.5
    light_kw = derived["lighting_kw"].to_numpy(dtype=float)
    vent = derived["ventilation_rate_pct"].to_numpy(dtype=float)
    outdoor = derived["outdoor_temp_c"].to_numpy(dtype=float)
    target = derived["target_temp_c"].to_numpy(dtype=float)
    temp_dev = derived["temp_deviation_c"].to_numpy(dtype=float)
    age_h = derived["setpoint_change_age_h"].to_numpy(dtype=float)
    past_grace = age_h >= thresholds.setpoint_grace_hours

    r_light = is_off_schedule & (light_kw > light_limit_kw)
    r_vent = (
        (vent >= thresholds.vent_open_pct)
        & (np.abs(outdoor - target) >= thresholds.vent_weather_delta_c)
        & (np.abs(temp_dev) >= thresholds.vent_indoor_deviation_c)
        & past_grace
    )
    r_temp = past_grace & (np.abs(temp_dev) >= thresholds.temp_deviation_c)

    s_light = np.where(
        r_light,
        np.clip(0.55 + 0.15 * (light_kw / max(light_limit_kw, 1e-6) - 1.0), 0.55, 1.0),
        0.0,
    )
    s_vent = np.where(
        r_vent,
        np.clip(0.55 + 0.05 * (vent - thresholds.vent_open_pct), 0.55, 1.0),
        0.0,
    )
    s_temp = np.where(
        r_temp,
        np.clip(0.55 + 0.15 * (np.abs(temp_dev) - thresholds.temp_deviation_c), 0.55, 1.0),
        0.0,
    )
    score = np.maximum(np.maximum(s_light, s_vent), s_temp)
    flag = r_light | r_vent | r_temp

    # 仅为真正触发规则的小比例时段生成格式化中文原因，正常时段直接填固定常量字符串，
    # 避免对全年数千个正常小时做无意义的多浮点格式化拼接（输出字符串列表与旧版完全一致）。
    reasons: list[str] = ["无硬规则触发"] * len(derived)
    for i in np.flatnonzero(flag):
        idx = int(i)
        items: list[str] = []
        if r_light[idx]:
            items.append(f"非计划补光({light_kw[idx]:.1f}>{light_limit_kw:.1f}kW)")
        if r_vent[idx]:
            items.append(f"高通风且室温偏离({vent[idx]:.0f}%/{temp_dev[idx]:+.2f}°C)")
        if r_temp[idx]:
            items.append(f"过缓冲期后室温偏离({temp_dev[idx]:+.2f}°C)")
        reasons[idx] = "；".join(items)
    return flag, score, reasons


def _residual_detector(
    derived: pd.DataFrame, config: DetectorConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    y = derived["energy_total_kwh"].to_numpy(dtype=float)
    x_expected = derived.loc[:, EXPECTED_BASELINE_FEATURES].astype(float)
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=0.06,
        max_iter=220,
        max_depth=4,
        min_samples_leaf=30,
        l2_regularization=2.0,
        random_state=int(config.random_state),
    )
    with threadpool_limits(limits=2):
        model.fit(x_expected, y)
        expected = model.predict(x_expected)
    residual = y - expected

    residual_series = pd.Series(residual)
    roll_med = (
        residual_series.shift(1)
        .rolling(window=config.residual_window_hours, min_periods=config.residual_min_periods)
        .median()
        .to_numpy(dtype=float)
    )
    valid_window = np.isfinite(roll_med)

    # Global robust MAD scale prevents local variance collapse from inflating normal noise.
    global_scale = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
    scale_denom = max(global_scale, 0.03 * float(np.median(y)), 0.5)
    robust_z = np.zeros(len(residual), dtype=float)
    robust_z[valid_window] = (residual[valid_window] - roll_med[valid_window]) / scale_denom

    w_flat = config.flatline_window_hours
    e_series = derived["energy_total_kwh"]
    e_std = e_series.rolling(window=w_flat, min_periods=w_flat).std().to_numpy(dtype=float)
    out_temp = derived["outdoor_temp_c"]
    out_range = (
        out_temp.rolling(window=w_flat, min_periods=w_flat).max()
        - out_temp.rolling(window=w_flat, min_periods=w_flat).min()
    ).to_numpy(dtype=float)
    flatline_flag = (e_std <= config.flatline_std_kwh) & (out_range >= 0.25)

    residual_flag = (
        (np.abs(robust_z) >= config.residual_z_threshold) & valid_window
    ) | flatline_flag
    z_score = np.clip(np.abs(robust_z) / (2.0 * config.residual_z_threshold), 0.0, 1.0)
    score = np.where(flatline_flag, np.maximum(0.88, z_score), z_score)
    return expected, residual, robust_z, score, residual_flag, flatline_flag


def run_anomaly_detection(
    df: pd.DataFrame,
    config: DetectorConfig | None = None,
    thresholds: RuleThresholds | None = None,
) -> DetectionResult:
    """Run all detectors independently, then combine by transparent vote count."""
    cfg = config or DetectorConfig()
    th = thresholds or RuleThresholds()
    out = add_derived_features(df, cfg.heating_balance_temp, cfg.cooling_balance_temp)
    n = len(out)
    if n < 24:
        raise ValueError("异常检测至少需要 24 行数据。")

    rule_flag, rule_score, rule_reasons = _rule_detector(out, th, cfg.area_m2)
    expected, residual, robust_z, residual_score, residual_flag, flatline_flag = _residual_detector(
        out, cfg
    )
    out["residual_kwh"] = residual

    x_if = anomaly_if_frame(out)
    if x_if.isna().any().any():
        x_if = x_if.fillna(x_if.median())
    iso = IsolationForest(
        n_estimators=200,
        contamination=float(cfg.contamination),
        random_state=int(cfg.random_state),
        n_jobs=1,
    )
    with threadpool_limits(limits=2):
        iso.fit(x_if)
        isolation_flag = iso.predict(x_if) == -1
        decision = iso.decision_function(x_if)
    isolation_score = 1.0 / (1.0 + np.exp(np.clip(14.0 * decision, -50.0, 50.0)))

    vote_count = rule_flag.astype(int) + residual_flag.astype(int) + isolation_flag.astype(int)
    if cfg.strategy == "any":
        ensemble_flag = vote_count >= 1
    elif cfg.strategy == "all":
        ensemble_flag = vote_count >= 3
    else:
        ensemble_flag = vote_count >= 2

    mean_method_score = (rule_score + residual_score + isolation_score) / 3.0
    anomaly_score = np.clip(0.5 * (vote_count / 3.0) + 0.5 * mean_method_score, 0.0, 1.0)

    out["expected_energy_kwh"] = expected
    out["robust_z"] = robust_z
    out["flatline_flag"] = flatline_flag
    out["rule_flag"] = rule_flag.astype(bool)
    out["rule_score"] = rule_score
    out["rule_reasons"] = rule_reasons
    out["residual_flag"] = residual_flag.astype(bool)
    out["residual_score"] = residual_score
    out["isolation_flag"] = isolation_flag.astype(bool)
    out["isolation_score"] = isolation_score
    out["vote_count"] = vote_count.astype(int)
    out["anomaly_flag"] = ensemble_flag.astype(bool)
    out["anomaly_score"] = anomaly_score

    signatures: list[str] = []
    codes: list[str] = []
    short_names = (("规则", rule_flag), ("残差", residual_flag), ("孤林", isolation_flag))
    for i in range(n):
        active = [label for label, arr in short_names if bool(arr[i])]
        signatures.append(" + ".join(active) if active else "未检出")
        codes.append(f"{int(rule_flag[i])}{int(residual_flag[i])}{int(isolation_flag[i])}")
    out["method_signature"] = signatures
    out["method_code"] = codes

    is_synthetic_series = out["is_synthetic"] if "is_synthetic" in out.columns else pd.Series(False)
    has_ground_truth = bool(is_synthetic_series.all()) and all(
        c in out.columns for c in GROUND_TRUTH_COLUMNS
    )

    flags_by_method = {
        "rule": rule_flag,
        "residual": residual_flag,
        "isolation": isolation_flag,
        "ensemble": ensemble_flag,
    }
    metric_rows: list[dict[str, object]] = []
    for method_key, arr in flags_by_method.items():
        label = (
            FUSION_STRATEGIES[cfg.strategy]
            if method_key == "ensemble"
            else METHOD_COLUMNS[method_key]
        )
        row: dict[str, object] = {
            "method": method_key,
            "method_label": label,
            "flagged_hours": int(np.sum(arr)),
        }
        if has_ground_truth:
            truth = out["synthetic_anomaly_flag"].to_numpy(dtype=int) == 1
            row.update(_binary_metrics(arr, truth))
        else:
            row.update(
                {
                    "tp": np.nan,
                    "fp": np.nan,
                    "fn": np.nan,
                    "precision": np.nan,
                    "recall": np.nan,
                    "f1": np.nan,
                }
            )
        metric_rows.append(row)
    metrics_df = pd.DataFrame(metric_rows)

    type_rows: list[dict[str, object]] = []
    if has_ground_truth:
        gt_type = out["synthetic_anomaly_type"].astype(str).to_numpy()
        for type_code, type_label in ANOMALY_TYPE_LABELS.items():
            if type_code == "normal":
                continue
            mask = gt_type == type_code
            total_type_hours = int(mask.sum())
            if total_type_hours == 0:
                continue
            for method_key, arr in flags_by_method.items():
                detected = int(np.sum(arr & mask))
                type_rows.append(
                    {
                        "type_code": type_code,
                        "type_label": type_label,
                        "method": method_key,
                        "method_label": "当前融合策略"
                        if method_key == "ensemble"
                        else METHOD_COLUMNS[method_key],
                        "total_hours": total_type_hours,
                        "detected_hours": detected,
                        "recall": detected / total_type_hours,
                    }
                )

    return DetectionResult(
        data=out,
        config=cfg,
        thresholds=th,
        metrics=metrics_df,
        type_metrics=pd.DataFrame(type_rows),
        has_ground_truth=has_ground_truth,
        model_features_snapshot={
            "isolation_forest_with_residual_context": list(ANOMALY_IF_FEATURES),
            "expected_energy_hgb_absolute_error": list(EXPECTED_BASELINE_FEATURES),
        },
    )
