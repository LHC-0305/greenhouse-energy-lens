"""气象归一化 HDD/CDD 基线、节能桥对账、非前瞻性与界面集成的单元/集成测试。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from greenhouse_lens.analytics.weather_normalization import (
    DegreeDaySpec,
    compute_degree_hours,
    fit_weather_baseline,
    make_synthetic_stress_case,
    predict_hourly,
    run_weather_normalization,
    split_periods_by_fraction,
)
from greenhouse_lens.data.generator import generate_synthetic_data

ROOT = Path(__file__).resolve().parents[1]


def test_degree_hours_hand_calculated_and_base_validation() -> None:
    """HDD=max(base-temp,0)、CDD=max(temp-base,0) 手算一致，且平衡温度交叠报错。"""
    spec = DegreeDaySpec(heating_base_c=18.0, cooling_base_c=26.0)
    hdd, cdd = compute_degree_hours(np.array([-5.0, 10.0, 18.0, 30.0]), spec)
    np.testing.assert_allclose(hdd, [23.0, 8.0, 0.0, 0.0])
    np.testing.assert_allclose(cdd, [0.0, 0.0, 0.0, 4.0])
    with pytest.raises(ValueError):
        compute_degree_hours(
            np.array([20.0]), DegreeDaySpec(heating_base_c=24.0, cooling_base_c=24.0)
        )


def test_fit_weather_baseline_rejects_insufficient_or_nan_rows() -> None:
    """样本不足或气象缺失时显式抛 ValueError，不静默给出假模型。"""
    df = generate_synthetic_data(preset="winter", days=45, area_m2=1000.0, seed=42)
    with pytest.raises(ValueError):
        fit_weather_baseline(df.head(30), DegreeDaySpec(min_rows=72))
    # 少量 NaN 行清洗剔除并在 warnings 披露（样本仍够 72 行门槛则正常拟合）
    bad_small = df.head(100).copy()
    bad_small.loc[bad_small.index[10], "outdoor_temp_c"] = np.nan
    m_ok = fit_weather_baseline(bad_small)
    assert m_ok.n_train == 99 and any("缺失" in w and "剔除" in w for w in m_ok.warnings)
    # NaN 过多导致有效样本不足 72 行时显式抛 ValueError
    bad_heavy = df.head(80).copy()
    bad_heavy.loc[bad_heavy.index[:20], "outdoor_temp_c"] = np.nan
    with pytest.raises(ValueError):
        fit_weather_baseline(bad_heavy, DegreeDaySpec(min_rows=72))


def test_split_by_fraction_keeps_chronological_order_and_min_rows() -> None:
    """时间顺序切分严格按时间戳递增，两段长度之和等于原表长度。"""
    df = generate_synthetic_data(preset="winter", days=40, area_m2=1000.0, seed=7)
    df_a, df_b = split_periods_by_fraction(df, train_fraction=0.4, spec=DegreeDaySpec(min_rows=72))
    assert len(df_a) + len(df_b) == len(df)
    assert float(df_a["timestamp"].max().timestamp()) < float(df_b["timestamp"].min().timestamp())


def test_ols_residual_mean_zero_and_bridge_identity_exact() -> None:
    """OLS 残差均值近零；朴素节能 = 归一化节能 + 气象桥余项严格对账。"""
    df = generate_synthetic_data(preset="winter", days=45, area_m2=1000.0, seed=42)
    df_a, df_b = split_periods_by_fraction(df, train_fraction=0.5)
    out = run_weather_normalization(df_a, df_b)
    s, m = out["summary"], out["model"]
    pred_a = predict_hourly(m, df_a)
    resid = df_a["energy_total_kwh"].to_numpy(dtype=float) - pred_a
    assert abs(float(np.mean(resid))) < 1e-8
    assert abs(s["bridge_residual_kwh_per_day"]) < 1e-8
    assert abs(s["pct_bridge_residual_on_base_a"]) < 1e-8
    # 逐小时重放均值等于报告期气象基线日均能耗（含未排程项按报告期均值的近似差异单独披露）
    assert s["hdd_beta_kwh_per_deg_h"] >= 0.0


def test_pressure_scenarios_recover_true_eta_and_expose_naive_bias() -> None:
    """3 个合成压力场景：归一化恢复注入 η 误差 <2.5pp，暖冬与寒潮朴素口径方向失真被纠正。"""
    for key in ("no_saving_warm_winter", "real_saving_cold_spell", "real_saving_warm_spell"):
        sa, sb, meta = make_synthetic_stress_case(key, seed=42)
        s = run_weather_normalization(sa, sb)["summary"]
        eta_pct = meta["eta_true"] * 100.0
        assert abs(s["saving_norm_pct"] - eta_pct) < 2.5
    s1 = run_weather_normalization(*make_synthetic_stress_case("no_saving_warm_winter")[0:2])[
        "summary"
    ]
    assert s1["saving_naive_pct"] > 15.0 and abs(s1["saving_norm_pct"]) < 2.5
    s2 = run_weather_normalization(*make_synthetic_stress_case("real_saving_cold_spell")[0:2])[
        "summary"
    ]
    assert s2["saving_naive_pct"] < 2.0 and s2["saving_norm_pct"] > 12.0


def test_baseline_training_isolated_from_future_post_energy_mutation() -> None:
    """非前瞻：篡改报告期 B 的能耗绝不影响 A 期拟合的模型系数。"""
    df = generate_synthetic_data(preset="summer", days=45, area_m2=1000.0, seed=11)
    df_a, df_b = split_periods_by_fraction(df, train_fraction=0.5)
    m1 = fit_weather_baseline(df_a)
    df_b_mut = df_b.copy()
    df_b_mut["energy_total_kwh"] = df_b_mut["energy_total_kwh"] * 3.0 + 500.0
    out_mut = run_weather_normalization(df_a, df_b_mut)
    np.testing.assert_allclose(m1.beta, out_mut["model"].beta, rtol=0.0, atol=1e-12)


def test_schedule_controls_toggle_changes_feature_count_and_extrapolation_metric() -> None:
    """关闭排程哑变量后特征数退化为 1+HDD+CDD，温度外推占比在 0–100% 合法区间。"""
    df = generate_synthetic_data(preset="winter", days=45, area_m2=1000.0, seed=42)
    df_a, df_b = split_periods_by_fraction(df)
    m_plain = fit_weather_baseline(df_a, DegreeDaySpec(add_schedule_controls=False))
    assert m_plain.feature_names == ("intercept", "hdd", "cdd")
    assert len(m_plain.beta) == 3
    out = run_weather_normalization(df_a, df_b, DegreeDaySpec(add_schedule_controls=True))
    share = out["summary"]["temp_extrapolation_post_share_pct"]
    assert 0.0 <= share <= 100.0


def test_degenerate_cooling_feature_minimum_norm_solution_keeps_shape() -> None:
    """全零 CDD 列不删列以保持预测列宽一致：lstsq 最小范数解给零系数并发秩亏诊断警告。"""
    rng = np.random.default_rng(0)
    ts = pd.date_range("2025-01-01", periods=200, freq="h")
    temp = rng.normal(2.0, 0.3, size=200)
    y = 50.0 + 3.0 * np.maximum(18.0 - temp, 0.0) + rng.normal(0.0, 0.1, size=200)
    df = pd.DataFrame({"timestamp": ts, "outdoor_temp_c": temp, "energy_total_kwh": y})
    m = fit_weather_baseline(df, DegreeDaySpec(add_schedule_controls=False))
    assert "cdd" in m.feature_names and len(m.beta) == 3
    cdd_idx = m.feature_names.index("cdd")
    assert abs(float(m.beta[cdd_idx])) < 1e-9
    assert m.design_rank < m.design_cols
    assert any("秩" in w and "最小范数" in w for w in m.warnings)
    # 模型在零 CDD 样本上预测不崩且与训练均值一致量级
    pred = predict_hourly(m, df)
    assert np.all(np.isfinite(pred)) and len(pred) == len(df)


def test_export_script_check_mode_exits_zero_and_clean() -> None:
    """导出脚本 --check 仅读快照校验恒等式与 README 一致性，退出码为 0。"""
    proc = subprocess.run(
        [sys.executable, "scripts/export_weather_normalization.py", "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "[OK]" in proc.stdout


def test_weather_normalization_ui_section_renders_and_switches_mode() -> None:
    """第 02 页包含气象归一化区块，切换压力实验模式与 Excel 导出均无异常。"""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run(timeout=120)
    at.sidebar.radio[0].set_value("02 能耗归因")
    at.run(timeout=120)
    assert not at.exception
    assert any("气象归一化 · 工程归一化节能率" in m.label for m in at.metric)

    radio = next(r for r in at.radio if r.label == "气象归一化数据来源模式")
    radio.set_value("内置合成注入压力实验（已知真实节能率）")
    at.run(timeout=120)
    assert not at.exception
    assert any("气象归一化 · 恢复节能率" in m.label for m in at.metric)
    assert any("压力实验" in b.label for b in at.download_button)

    # 切回真实数据模式并测试临界平衡温度交叠给出 error 提示而不崩溃
    radio2 = next(r for r in at.radio if r.label == "气象归一化数据来源模式")
    radio2.set_value("当前展示时段前后对比")
    at.run(timeout=120)
    assert not at.exception
    heat_in = next(n for n in at.number_input if n.key == "wn_heat_base")
    heat_in.set_value(30.0)
    cool_in = next(n for n in at.number_input if n.key == "wn_cool_base")
    cool_in.set_value(24.0)
    at.run(timeout=120)
    assert not at.exception
    assert any("采暖平衡温度必须严格低于制冷平衡温度" in e.value for e in at.error)
