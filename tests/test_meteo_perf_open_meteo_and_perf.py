"""meteo_perf 新增测试：P3 真实公开气象实证与规则原因向量化的正确性。"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from greenhouse_lens.analytics.weather_normalization import (  # noqa: E402
    DegreeDaySpec,
    compute_degree_hours,
    load_open_meteo_hourly_weather,
    run_open_meteo_shenyang_case,
)

DATA_FILE = ROOT / "data/public/open_meteo_shenyang_hourly_2022_2024.json"
META_FILE = ROOT / "data/public/open_meteo_shenyang_hourly_2022_2024.meta.json"


def test_public_weather_cache_integrity_and_hash() -> None:
    """缓存公开气象 JSON 与 meta 中 SHA256 一致，且 13176 个小时连续无缺测。"""
    raw = DATA_FILE.read_bytes()
    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    assert hashlib.sha256(raw).hexdigest() == meta["canonical_compact_sha256"]
    assert meta["license"].startswith("CC BY 4.0")
    assert meta["latitude"] == pytest.approx(41.80)
    assert meta["longitude"] == pytest.approx(123.43)
    df = load_open_meteo_hourly_weather(json.loads(raw.decode("utf-8")))
    assert len(df) == meta["n_hours"] == 13176
    assert df["outdoor_temp_c"].isna().sum() == 0
    assert float(df["outdoor_temp_c"].min()) > -40.0 and float(df["outdoor_temp_c"].max()) < 35.0
    diffs = df["timestamp"].diff().dropna()
    assert (diffs == diffs.iloc[0]).all()


def test_load_weather_rejects_bad_payload() -> None:
    """非法 Open-Meteo 载荷结构、缺失温度与断点时间步应抛 ValueError。"""
    with pytest.raises(ValueError):
        load_open_meteo_hourly_weather({"bad": 1})
    good_t = [f"2023-01-01T{h:02d}:00" for h in range(5)]
    with pytest.raises(ValueError):
        load_open_meteo_hourly_weather(
            {"hourly": {"time": good_t, "temperature_2m": [0.0, None, 1.0, 2.0, 3.0]}}
        )
    bad_gap_t = [good_t[i] for i in (0, 1, 3, 4)]
    with pytest.raises(ValueError):
        load_open_meteo_hourly_weather(
            {"hourly": {"time": bad_gap_t, "temperature_2m": [0.0, 1.0, 2.0, 3.0]}}
        )


def test_open_meteo_case_hdd_math_bridge_and_recovery() -> None:
    """真实 HDD18 手算一致、桥式恒等式成立、度日归一化比朴素同比误差小一个数量级以上。"""
    case = run_open_meteo_shenyang_case(DATA_FILE)
    wf = case["weather_facts"]
    att = case["attribution"]
    payload = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    df = load_open_meteo_hourly_weather(payload)
    a_sub = df[(df["timestamp"] >= "2022-11-01") & (df["timestamp"] <= "2023-03-31 23:00:00")]
    b_sub = df[(df["timestamp"] >= "2023-11-01") & (df["timestamp"] <= "2024-03-31 23:00:00")]
    spec = DegreeDaySpec()
    hdd_a_hand = float(
        np.sum(compute_degree_hours(a_sub["outdoor_temp_c"].to_numpy(), spec)[0]) / 24.0
    )
    hdd_b_hand = float(
        np.sum(compute_degree_hours(b_sub["outdoor_temp_c"].to_numpy(), spec)[0]) / 24.0
    )
    assert wf["hdd18_a_c_day"] == pytest.approx(hdd_a_hand, rel=0, abs=1e-9)
    assert wf["hdd18_b_c_day"] == pytest.approx(hdd_b_hand, rel=0, abs=1e-9)
    assert abs(att["bridge_residual_kwh_per_day"]) < 1e-6
    assert abs(att["norm_abs_error_kwh_per_day"]) < 0.02 * abs(att["naive_abs_error_kwh_per_day"])
    assert abs(att["norm_rel_error_pct"]) < 2.0
    # B period was genuinely colder than A period in real Shenyang weather
    assert wf["hdd18_b_c_day"] > wf["hdd18_a_c_day"]
    assert wf["mean_temp_b_c"] < wf["mean_temp_a_c"]


def test_open_meteo_case_invalid_retrofit_rejected() -> None:
    """非法改造比例应抛出 ValueError。"""
    with pytest.raises(ValueError):
        run_open_meteo_shenyang_case(DATA_FILE, retrofit_loss_reduction_frac=1.5)


def test_rule_detector_reasons_match_reference() -> None:
    """P3 规则检测器优化后 flag、score 与原因字符串与独立参考逻辑完全一致。"""
    from greenhouse_lens.analytics import anomaly as an_mod

    rng = np.random.default_rng(123)
    n = 400
    light_kw = rng.uniform(0, 300, size=n)
    light_kw[::5] = 0.0
    vent = rng.uniform(0, 100, size=n)
    outdoor = rng.uniform(-15, 30, size=n)
    target = np.full(n, 22.0)
    temp_dev = rng.uniform(-8, 8, size=n)
    age_h = rng.uniform(0, 48, size=n)
    sched = rng.integers(0, 2, size=n)
    area = 1200.0
    import pandas as pd

    derived = pd.DataFrame(
        {
            "lighting_kw": light_kw,
            "ventilation_rate_pct": vent,
            "outdoor_temp_c": outdoor,
            "target_temp_c": target,
            "temp_deviation_c": temp_dev,
            "setpoint_change_age_h": age_h,
            "is_lighting_schedule": sched,
        }
    )
    th = an_mod.RuleThresholds()
    flag, score, reasons = an_mod._rule_detector(derived, th, area)

    light_limit = th.lighting_off_kw_per_1000m2 * (area / 1000.0)
    past = age_h >= th.setpoint_grace_hours
    rl = (sched < 0.5) & (light_kw > light_limit)
    rv = (
        (vent >= th.vent_open_pct)
        & (np.abs(outdoor - target) >= th.vent_weather_delta_c)
        & (np.abs(temp_dev) >= th.vent_indoor_deviation_c)
        & past
    )
    rt = past & (np.abs(temp_dev) >= th.temp_deviation_c)
    ref_flag = rl | rv | rt
    ref_reasons = []
    for i in range(n):
        items = []
        if rl[i]:
            items.append(f"非计划补光({light_kw[i]:.1f}>{light_limit:.1f}kW)")
        if rv[i]:
            items.append(f"高通风且室温偏离({vent[i]:.0f}%/{temp_dev[i]:+.2f}°C)")
        if rt[i]:
            items.append(f"过缓冲期后室温偏离({temp_dev[i]:+.2f}°C)")
        ref_reasons.append("；".join(items) if items else "无硬规则触发")
    assert np.array_equal(flag, ref_flag)
    assert reasons == ref_reasons
    assert np.all(score[ref_flag] >= 0.55 - 1e-12)


def test_export_script_offline_check() -> None:
    """export_open_meteo_case.py --check 离线秒级通过。"""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/export_open_meteo_case.py"), "--check"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
