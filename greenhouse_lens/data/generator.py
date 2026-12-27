"""Deterministic, physically inspired synthetic greenhouse time-series generator.

This is an explicit demonstration simulator, not a CFD model, not calibrated on real
measurements, and not derived from any competition model or proprietary parameter set.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from greenhouse_lens.config import ENERGY_COMPONENT_COLUMNS, PRESET_CONFIGS
from greenhouse_lens.data.features import add_derived_features

HEAT_PUMP_COP = 2.6
COOLING_COP = 3.1


def _ar1(rng: np.random.Generator, n: int, rho: float, sigma: float) -> np.ndarray:
    innovations = rng.normal(0.0, sigma, size=n)
    values = np.empty(n, dtype=float)
    values[0] = innovations[0]
    for i in range(1, n):
        values[i] = rho * values[i - 1] + innovations[i]
    return values


def _schedule_mask(hour: np.ndarray, windows: tuple[tuple[int, int], ...]) -> np.ndarray:
    mask = np.zeros(hour.shape, dtype=bool)
    for start, end in windows:
        mask |= (hour >= start) & (hour < end)
    return mask


def _choose_segment_starts(
    df: pd.DataFrame,
    specs: list[tuple[str, int, object]],
) -> list[tuple[str, np.ndarray]]:
    """Place episodes in disjoint chronological segments after a 48-hour warm-up."""
    n = len(df)
    lower = min(max(48, n // 14), max(24, n - 80))
    upper = max(lower + 12, n - 24)
    boundaries = np.linspace(lower, upper, len(specs) + 1).astype(int)

    hour = df["timestamp"].dt.hour.to_numpy()
    outdoor = df["outdoor_temp_c"].to_numpy()
    schedule = df["lighting_schedule"].to_numpy()

    chosen: list[tuple[str, np.ndarray]] = []
    for idx, (kind, duration, _) in enumerate(specs):
        seg_start = int(boundaries[idx]) + 1
        seg_end = min(int(boundaries[idx + 1]) - 2, n - duration - 2)
        duration_eff = min(duration, max(2, seg_end - seg_start - 1))
        candidates = np.arange(seg_start, max(seg_start + 1, seg_end - duration_eff + 1))
        if len(candidates) == 0:
            candidates = np.array([min(max(0, seg_start), n - duration_eff)])

        scores = np.zeros(len(candidates), dtype=float)
        for j, start in enumerate(candidates):
            h = int(hour[start])
            h_window = hour[start : start + duration_eff]
            o_window = outdoor[start : start + duration_eff]
            if kind == "lighting_left_on":
                scores[j] = 5.0 * np.mean(schedule[start : start + duration_eff] == 0) - abs(h - 12)
            elif kind == "vent_stuck_open":
                night_share = np.mean((h_window >= 21) | (h_window <= 5))
                scores[j] = 4.0 * night_share - 0.35 * float(np.mean(o_window))
            elif kind == "meter_flatline":
                scores[j] = -abs(h - 9)
            elif kind == "hvac_overrun":
                scores[j] = -abs(h - 13)
            elif kind == "night_base_load":
                scores[j] = 10.0 if h == 0 else (3.0 if h >= 22 else -abs(h))
            else:
                scores[j] = -abs(h - 14)

        best_start = int(candidates[int(np.argmax(scores))])
        chosen.append((kind, np.arange(best_start, best_start + duration_eff)))
    return chosen


def _scale_components_to_total(
    df: pd.DataFrame, positions: np.ndarray, target_total: float
) -> None:
    """Keep the accounting identity exact when a total meter freezes."""
    for pos in positions:
        values = df.loc[df.index[pos], ENERGY_COMPONENT_COLUMNS].to_numpy(dtype=float)
        total = float(values.sum())
        weights = np.full(len(values), 1.0 / len(values)) if total <= 1e-9 else values / total
        scaled = np.round(weights * target_total, 3)
        # Put rounding residual into non-negative miscellaneous load.
        other_idx = ENERGY_COMPONENT_COLUMNS.index("energy_other_kwh")
        remainder = round(target_total - float(scaled.sum()), 3)
        scaled[other_idx] = round(max(0.0, scaled[other_idx] + remainder), 3)
        remainder2 = round(target_total - float(scaled.sum()), 3)
        scaled[0] = round(max(0.0, scaled[0] + remainder2), 3)
        for col, val in zip(ENERGY_COMPONENT_COLUMNS, scaled, strict=True):
            df.loc[df.index[pos], col] = val
        df.loc[df.index[pos], "energy_total_kwh"] = round(
            float(df.loc[df.index[pos], ENERGY_COMPONENT_COLUMNS].sum()), 3
        )


def generate_synthetic_data(
    preset: str = "winter",
    days: int = 45,
    area_m2: float = 1000.0,
    seed: int = 42,
    start_date: str | None = None,
    inject_anomalies: bool = True,
) -> pd.DataFrame:
    """Generate hourly synthetic greenhouse data with explicit ground-truth labels.

    Energy convention: electricity-equivalent consumption in kWh per hourly interval
    (heat pump COP assumptions are embedded in the simulator and documented).
    """
    if preset not in PRESET_CONFIGS:
        raise ValueError(f"未知季节预设：{preset}")
    if not 7 <= int(days) <= 366:
        raise ValueError("合成天数必须在 7 到 366 天之间。")
    if not 50 <= float(area_m2) <= 100_000:
        raise ValueError("温室面积必须在 50 到 100000 m² 之间。")

    cfg = PRESET_CONFIGS[preset]
    rng = np.random.default_rng(int(seed))
    days = int(days)
    area_m2 = float(area_m2)
    scale = area_m2 / 1000.0
    n = days * 24

    start_str = start_date if start_date is not None else str(cfg["start_date"])
    timestamps = pd.date_range(start=str(start_str), periods=n, freq="h")
    hour = timestamps.hour.to_numpy(dtype=float)
    t = np.arange(n, dtype=float)

    # Weather fronts + diurnal cycle + autocorrelated measurement variability.
    front = 2.1 * np.sin(2 * np.pi * t / (24 * 5.3) + rng.uniform(0, 2 * np.pi))
    outdoor_temp = (
        float(cfg["outdoor_mean_c"])
        + float(cfg["diurnal_amp_c"]) * np.sin(2 * np.pi * (hour - 9) / 24)
        + front
        + _ar1(rng, n, rho=0.86, sigma=0.42)
    )

    sunrise = float(cfg["sunrise"])
    sunset = float(cfg["sunset"])
    daylight_phase = (hour - sunrise) / (sunset - sunrise)
    daylight_shape = np.where(
        (daylight_phase > 0) & (daylight_phase < 1),
        np.sin(np.pi * np.clip(daylight_phase, 0, 1)) ** 1.35,
        0.0,
    )
    cloud_factor = np.clip(0.86 + _ar1(rng, n, rho=0.94, sigma=0.035), 0.35, 1.06)
    sudden_cloud = rng.random(n) < 0.012
    cloud_factor[sudden_cloud] *= 0.55
    solar = np.where(
        daylight_shape > 0, float(cfg["solar_peak_wm2"]) * daylight_shape * cloud_factor, 0.0
    )
    solar = np.clip(solar + np.where(solar > 0, rng.normal(0, 3.0, n), 0.0), 0.0, 1150.0)

    wind_speed = np.clip(
        1.7
        + 0.7 * np.abs(np.sin(2 * np.pi * (t + 7) / (24 * 3.7)))
        + rng.gamma(1.8, 0.55, size=n)
        + 0.25 * _ar1(rng, n, rho=0.7, sigma=0.3),
        0.2,
        12.0,
    )
    outdoor_humidity = np.clip(
        80.0
        - 1.5 * (outdoor_temp - float(cfg["outdoor_mean_c"]))
        - 15.0 * (solar / 600.0)
        + _ar1(rng, n, sigma=2.2, rho=0.8),
        25.0,
        98.0,
    )

    target_temp = np.where(
        (hour >= 6) & (hour < 18),
        float(cfg["target_day_c"]),
        float(cfg["target_night_c"]),
    )
    light_windows = cfg["light_start_end"]  # type: ignore[assignment]
    lighting_schedule = _schedule_mask(timestamps.hour.to_numpy(), light_windows).astype(int)
    lighting_rated_kw = float(cfg["lighting_rated_kw_per_1000m2"]) * scale

    day_mask = (hour >= sunrise) & (hour < sunset)
    base_vent = np.where(
        day_mask,
        float(cfg["base_vent_day_pct"]),
        float(cfg["base_vent_night_pct"]),
    )
    cooling_pressure = np.maximum(0.0, outdoor_temp - (target_temp - 1.5)) * 3.0
    ventilation = np.clip(
        base_vent + cooling_pressure + 2.5 * (solar / 500.0) + rng.normal(0, 3.0, n),
        3.0,
        68.0,
    )

    # Coupled first-order thermal inertia and heat pump loads.
    ua_unit = 2.3 + 0.28 * wind_speed + 0.028 * ventilation  # kW/K per 1000 m²
    solar_gain_unit = 0.085 * solar  # effective post-transmission solar heat gain, kW per 1000 m²
    indoor_temp = np.empty(n, dtype=float)
    heating_kwh = np.zeros(n, dtype=float)
    cooling_kwh = np.zeros(n, dtype=float)
    prev_temp = float(cfg["target_night_c"])

    for i in range(n):
        free_float_temp = outdoor_temp[i] + solar_gain_unit[i] / ua_unit[i]
        gap = free_float_temp - target_temp[i]
        if gap < -0.8:
            desired_temp = target_temp[i] - min(1.15, 0.045 * abs(gap))
        elif gap > 1.2:
            desired_temp = target_temp[i] + min(1.2, 0.04 * gap)
        else:
            desired_temp = free_float_temp

        indoor_temp[i] = 0.45 * prev_temp + 0.55 * desired_temp + rng.normal(0.0, 0.16)
        prev_temp = indoor_temp[i]

        thermal_hvac_unit = ua_unit[i] * (indoor_temp[i] - outdoor_temp[i]) - solar_gain_unit[i]
        heating_kwh[i] = max(0.0, thermal_hvac_unit - 0.8) * scale / HEAT_PUMP_COP
        cooling_kwh[i] = max(0.0, -thermal_hvac_unit - 1.0) * scale / COOLING_COP

    # Humidity and CO2 are plausible state indicators, not direct model inputs.
    irrigation_mask = day_mask & (
        (timestamps.hour.to_numpy() == 9) | ((solar > 450) & (timestamps.hour.to_numpy() == 13))
    )
    irrigation_l_m2 = np.where(irrigation_mask, rng.uniform(0.9, 1.5, size=n), 0.0)
    recent_irrigation = np.convolve(irrigation_l_m2, np.ones(3) / 3.0, mode="same")
    indoor_humidity = np.clip(
        0.35 * outdoor_humidity
        + 43.0
        + 12.0 * recent_irrigation
        - 0.22 * ventilation
        - 0.45 * np.maximum(0.0, indoor_temp - outdoor_temp - 12.0)
        + rng.normal(0.0, 1.5, size=n),
        28.0,
        97.0,
    )
    photosynthesis = np.clip(solar / max(1.0, float(cfg["solar_peak_wm2"])), 0.0, 1.0)
    co2_ppm = np.clip(
        430.0
        + 760.0 * np.maximum(0.0, 1.0 - ventilation / 60.0) * (1.0 - 0.62 * photosynthesis)
        + rng.normal(0.0, 28.0, size=n),
        400.0,
        1400.0,
    )

    lighting_kw_arr = np.round(
        lighting_rated_kw * lighting_schedule * (1.0 + rng.normal(0.0, 0.012, size=n)), 3
    )
    ventilation_kwh = np.maximum(
        0.2, scale * (0.65 + 0.052 * ventilation) * (1.0 + rng.normal(0, 0.035, n))
    )
    irrigation_kwh = np.where(irrigation_mask, scale * rng.uniform(1.2, 1.8, size=n), 0.025 * scale)
    other_kwh = np.clip(
        scale * (1.25 + 0.018 * np.maximum(0.0, indoor_humidity - 70.0)) + rng.normal(0, 0.22, n),
        0.3 * scale,
        None,
    )

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "outdoor_temp_c": np.round(outdoor_temp, 3),
            "indoor_temp_c": np.round(indoor_temp, 3),
            "target_temp_c": np.round(target_temp, 3),
            "solar_radiation_wm2": np.round(solar, 2),
            "wind_speed_ms": np.round(wind_speed, 3),
            "outdoor_humidity_pct": np.round(outdoor_humidity, 2),
            "indoor_humidity_pct": np.round(indoor_humidity, 2),
            "co2_ppm": np.round(co2_ppm, 1),
            "ventilation_rate_pct": np.round(ventilation, 2),
            "lighting_schedule": lighting_schedule.astype(int),
            "lighting_kw": np.round(lighting_kw_arr, 3),
            "irrigation_l_m2": np.round(irrigation_l_m2, 3),
            "energy_heating_kwh": np.round(heating_kwh, 3),
            "energy_cooling_kwh": np.round(cooling_kwh, 3),
            "energy_lighting_kwh": np.round(lighting_kw_arr, 3),
            "energy_ventilation_kwh": np.round(ventilation_kwh, 3),
            "energy_irrigation_kwh": np.round(irrigation_kwh, 3),
            "energy_other_kwh": np.round(other_kwh, 3),
            "is_synthetic": True,
            "synthetic_anomaly_flag": np.zeros(n, dtype=int),
            "synthetic_anomaly_type": "normal",
        }
    )
    df["energy_total_kwh"] = df[ENERGY_COMPONENT_COLUMNS].sum(axis=1).round(3)

    if inject_anomalies:
        specs: list[tuple[str, int, object]] = [
            ("lighting_left_on", 5, None),
            ("vent_stuck_open", 6, None),
            ("meter_flatline", 6, None),
            ("hvac_overrun", 7, None),
            ("night_base_load", 7, None),
            ("power_surge", 4, None),
        ]
        placements = _choose_segment_starts(df, specs)
        for kind, positions in placements:
            idx = df.index[positions]
            df.loc[idx, "synthetic_anomaly_flag"] = 1
            df.loc[idx, "synthetic_anomaly_type"] = kind

            if kind == "lighting_left_on":
                extra_kw = lighting_rated_kw * rng.uniform(0.96, 1.03, size=len(idx))
                df.loc[idx, "lighting_kw"] = np.round(extra_kw, 3)
                df.loc[idx, "energy_lighting_kwh"] = df.loc[idx, "lighting_kw"]
                df.loc[idx, "indoor_temp_c"] = (df.loc[idx, "indoor_temp_c"] + 0.7).round(3)

            elif kind == "vent_stuck_open":
                old_vent = df.loc[idx, "ventilation_rate_pct"].to_numpy()
                new_vent = rng.uniform(88.0, 96.0, size=len(idx))
                df.loc[idx, "ventilation_rate_pct"] = np.round(new_vent, 2)
                vent_delta = new_vent - old_vent
                outside_indoor_gap = (
                    df.loc[idx, "outdoor_temp_c"].to_numpy()
                    - df.loc[idx, "indoor_temp_c"].to_numpy()
                )
                thermal_gain_unit = 0.028 * vent_delta * outside_indoor_gap
                heat_loss_elec = np.maximum(0.0, -thermal_gain_unit) * scale / HEAT_PUMP_COP
                heat_gain_elec = np.maximum(0.0, thermal_gain_unit) * scale / COOLING_COP
                df.loc[idx, "energy_heating_kwh"] = (
                    df.loc[idx, "energy_heating_kwh"] + heat_loss_elec
                ).round(3)
                df.loc[idx, "energy_cooling_kwh"] = (
                    df.loc[idx, "energy_cooling_kwh"] + heat_gain_elec
                ).round(3)
                df.loc[idx, "energy_ventilation_kwh"] = (
                    df.loc[idx, "energy_ventilation_kwh"] + scale * 0.025 * vent_delta
                ).round(3)
                # Cold outside air cools the greenhouse; hot outside air warms it.
                indoor_shift = np.where(
                    df.loc[idx, "outdoor_temp_c"].to_numpy()
                    < df.loc[idx, "indoor_temp_c"].to_numpy(),
                    -np.minimum(2.6, 0.035 * vent_delta),
                    np.minimum(2.4, 0.03 * vent_delta),
                )
                df.loc[idx, "indoor_temp_c"] = (df.loc[idx, "indoor_temp_c"] + indoor_shift).round(
                    3
                )
                df.loc[idx, "indoor_humidity_pct"] = (
                    (df.loc[idx, "indoor_humidity_pct"] - np.minimum(16.0, 0.2 * vent_delta))
                    .clip(20.0, 98.0)
                    .round(2)
                )
                df.loc[idx, "co2_ppm"] = (0.5 * df.loc[idx, "co2_ppm"] + 0.5 * 430.0).round(1)

            elif kind == "meter_flatline":
                frozen_total = float(df.loc[df.index[positions[0] - 1], "energy_total_kwh"])
                _scale_components_to_total(df, positions, frozen_total)
                continue

            elif kind == "hvac_overrun":
                if float(cfg["outdoor_mean_c"]) < 20.0:
                    extra = rng.uniform(19.0, 27.0, size=len(idx)) * scale
                    df.loc[idx, "energy_heating_kwh"] = (
                        df.loc[idx, "energy_heating_kwh"] + extra
                    ).round(3)
                    df.loc[idx, "indoor_temp_c"] = (df.loc[idx, "indoor_temp_c"] + 2.5).round(3)
                else:
                    extra = rng.uniform(16.0, 23.0, size=len(idx)) * scale
                    df.loc[idx, "energy_cooling_kwh"] = (
                        df.loc[idx, "energy_cooling_kwh"] + extra
                    ).round(3)
                    df.loc[idx, "indoor_temp_c"] = (df.loc[idx, "indoor_temp_c"] - 2.5).round(3)

            elif kind == "night_base_load":
                extra = rng.uniform(9.5, 13.5, size=len(idx)) * scale
                df.loc[idx, "energy_other_kwh"] = (df.loc[idx, "energy_other_kwh"] + extra).round(3)

            elif kind == "power_surge":
                extra = rng.uniform(32.0, 48.0, size=len(idx)) * scale
                df.loc[idx, "energy_other_kwh"] = (df.loc[idx, "energy_other_kwh"] + extra).round(3)

            df.loc[idx, "energy_total_kwh"] = (
                df.loc[idx, ENERGY_COMPONENT_COLUMNS].sum(axis=1).round(3)
            )

    df["energy_total_kwh"] = df[ENERGY_COMPONENT_COLUMNS].sum(axis=1).round(3)
    df = add_derived_features(df)
    df.attrs["data_source"] = "synthetic"
    df.attrs["preset"] = preset
    df.attrs["seed"] = int(seed)
    df.attrs["area_m2"] = area_m2
    return df
