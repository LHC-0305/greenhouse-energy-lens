"""因果去偏深化核心模块（因果 DML、Newey–West HAC、在线保形与 Page CUSUM）单元/性质测试。

全部测试遵循仓库硬约束：
- 不在仓库目录产生任何 .csv/.xlsx/.pkl 等数据文件（负向篡改核验使用 tmp_path 与 monkeypatch 临时副本）；
- 不依赖 scipy；手算期望全部精确到小数点后 12 位；
- MC 集成测试只断言跨 OS 稳健的统计性质（去偏方向、RMSE 改善、安慰剂均值接近 0），不比较逐位浮点快照。
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from greenhouse_lens.analytics.causal_drift import (
    cusum_exact_arl0_markov_chain as markov_arl0,
)
from greenhouse_lens.analytics.causal_drift import (
    cusum_monte_carlo_arl0 as mc_arl0,
)
from greenhouse_lens.analytics.causal_drift import (
    dml_partial_linear_plr,
    linear_control_ols,
    newey_west_lrv,
    normal_cdf,
    online_conformal_upper_thresholds,
    page_cusum_upper,
    run_dml_confounding_benchmark,
    run_online_conformal_and_drift_benchmark,
    static_conformal_upper_thresholds,
)

ROOT = Path(__file__).resolve().parents[1]


def test_newey_west_lag0_equals_hc0_variance_and_lag1_hand_exact():
    """L=0 时精确等于总体样本方差；x=[1,2,4], L=1 时手算精确为 41/27。"""
    x = np.array([1.0, 2.0, 4.0, -0.5, 3.3, -2.1, 0.7])
    assert math.isclose(
        newey_west_lrv(x, max_lag=0), float(np.var(x, ddof=0)), rel_tol=0.0, abs_tol=1e-14
    )

    # 手算：x̄=7/3，xc=[-4/3, -1/3, 5/3]；γ0=(16+1+25)/9/3=42/27，
    # γ1=[(-4/3)(-1/3)+(-1/3)(5/3)]/3 = (4/9 - 5/9)/3 = -1/27，w1=0.5 → LRV = 42/27 + 2*0.5*(-1/27) = 41/27。
    assert math.isclose(
        newey_west_lrv([1.0, 2.0, 4.0], max_lag=1), 41.0 / 27.0, rel_tol=0.0, abs_tol=1e-12
    )


def test_linear_ols_hac0_matches_closed_form_sandwich():
    """无噪声线性模型 θ 精确恢复；加扰动时 L=0 标准误与直接三明治公式逐位对拍。"""
    t = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 8.0, 9.0, 11.0])
    x = np.arange(10, dtype=float).reshape(-1, 1) / 10.0
    y_clean = 2.5 + 3.0 * t + 1.2 * x.ravel()
    est_clean = linear_control_ols(y_clean, t, x, hac_lag=0)
    assert math.isclose(est_clean["theta"], 3.0, rel_tol=0.0, abs_tol=1e-11)
    assert est_clean["se_hac"] < 1e-10

    rng = np.random.default_rng(7)
    e = rng.normal(0.0, 1.0, size=len(t))
    y = y_clean + e
    est = linear_control_ols(y, t, x, hac_lag=0)
    u_mat = np.column_stack([x, np.ones(len(t))])
    t_orth = t - u_mat @ np.linalg.lstsq(u_mat, t, rcond=None)[0]
    resid = (
        y
        - np.column_stack([t, u_mat])
        @ np.linalg.lstsq(np.column_stack([t, u_mat]), y, rcond=None)[0]
    )
    psi = t_orth * resid
    se_direct = math.sqrt(float(np.sum(psi**2))) / float(np.sum(t_orth**2))
    assert math.isclose(est["se_hac"], se_direct, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        est["ci_high"] - est["ci_low"], 2 * 1.959963984540054 * est["se_hac"], abs_tol=1e-12
    )


def test_online_conformal_hand_order_statistic_and_strict_causality():
    """r=[0..20], α=0.2, W=10：第 10 小时过去窗 [0..9]，k=ceil(11*0.8)=9，第 9 个升序值是 8.0。"""
    r = np.arange(21, dtype=float)
    q = online_conformal_upper_thresholds(r, alpha=0.2, window_h=10, min_periods=10)
    assert np.isnan(q[:10]).all(), "预热期 min_periods 内必须返回 NaN，不得偷用未来样本填充"
    assert math.isclose(q[10], 8.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(q[11], 9.0, rel_tol=0.0, abs_tol=1e-12)  # 窗口 [1..10] 的第 9 个是 9

    # 非前瞻（因果性）负向证明：任意篡改第 15 小时及以后的未来残差，t<15 的所有历史阈值逐位不变
    r_mut = r.copy()
    r_mut[15:] = np.array([-999.0, 12345.0, -777.0, 55555.0, 888.0, -666.0])
    q_mut = online_conformal_upper_thresholds(r_mut, alpha=0.2, window_h=10, min_periods=10)
    for t in range(15):
        if math.isnan(q[t]):
            assert math.isnan(q_mut[t])
        else:
            assert q[t] == q_mut[t]


def test_static_conformal_excludes_calibration_window_from_scoring():
    """校准段 [0,50) 返回 NaN；α=0.1 下 m=50 的全 0 校准集给出固定阈值 q=0。"""
    r = np.concatenate([np.zeros(50), np.ones(50), np.zeros(50)])
    q, q_val = static_conformal_upper_thresholds(r, alpha=0.1, cal_start_h=0, cal_end_h=50)
    assert math.isclose(q_val, 0.0, abs_tol=1e-15)
    assert np.isnan(q[:50]).all()
    assert np.all(q[50:] == 0.0)


def test_page_cusum_exact_recursion_clamp_latch_and_target_k():
    """手算递推验证 C_t=max(0, C_{t-1}+z_t−k) 下限截断、首报索引与锁存不被负残差解除。"""
    # ref_mu=0, ref_sigma=1, target_shift_sigma=1.0 → k=0.5, h=2.0
    out = page_cusum_upper(
        [0.0, 2.0, 2.0, -20.0, 5.0], ref_mu=0.0, ref_sigma=1.0, target_shift_sigma=1.0, h=2.0
    )
    expected_c = [0.0, 1.5, 3.0, 0.0, 4.5]
    np.testing.assert_allclose(np.asarray(out["cusum"]), np.array(expected_c), rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(
        np.asarray(out["signal_active"]), np.array([False, False, True, False, True])
    )
    np.testing.assert_array_equal(
        np.asarray(out["alarm_latched"]), np.array([False, False, True, True, True])
    )
    assert out["first_alarm_index"] == 2
    assert math.isclose(out["k_slack"], 0.5, abs_tol=1e-15)


def test_cusum_markov_chain_arl0_matches_monte_carlo_within_tolerance():
    """k=0.5, h=5.0 下离散马尔可夫链精确 ARL0 与蒙特卡洛仿真一致（相对差 <15%，0 删失）。"""
    assert math.isclose(float(normal_cdf(0.0)), 0.5, abs_tol=1e-15)
    assert math.isclose(float(normal_cdf(1.959963984540054)), 0.975, abs_tol=1e-12)

    mk = markov_arl0(k_slack=0.5, h=5.0, n_states=300)
    mc = mc_arl0(k_slack=0.5, h=5.0, n_rep=300, max_len=20000, seed=2026)
    assert mk > 500.0, "h=5,k=0.5 的名义 ARL0 应为数百小时量级，防回归回符号写反的错误"
    assert int(mc["n_censored"]) == 0
    rel_err = abs(float(mc["arl0_mc_mean_uncensored_only"]) / mk - 1.0)
    assert rel_err < 0.15, (
        f"马尔可夫链 ARL0={mk:.1f} 与 MC={mc['arl0_mc_mean_uncensored_only']:.1f} 偏差过大"
    )


def test_dml_partial_linear_orthogonality_and_error_guards():
    """小规模合成数据上验证正交得分均值归零（机器精度），并检查零残差方差报错保护。"""
    rng = np.random.default_rng(123)
    n = 500
    x = rng.normal(size=(n, 3))
    t = 0.5 * x[:, 0] + rng.normal(0, 1.0, size=n)
    y = 1.5 * t + np.sin(x[:, 0]) + rng.normal(0, 0.5, size=n)
    res = dml_partial_linear_plr(y, t, x, n_splits=3, embargo=12, max_iter=30, seed=1)
    assert res["mean_abs_psi_orth_check"] < 1e-12
    assert res["t_res_std"] > 0.1

    with pytest.raises(ValueError, match="重叠"):
        # 令 T 完全由 X 决定：残差方差为 0，违反 positivity，必须显式抛错而非返回除零垃圾值
        dml_partial_linear_plr(y, x[:, 0] * 2.0, x, n_splits=3, embargo=12, max_iter=10, seed=1)


@pytest.fixture(scope="module")
def small_mc_result():
    """6 次重复的小规模 MC（确定性固定种子），只断言跨平台稳健的统计方向。"""
    return run_dml_confounding_benchmark(n_replications=6, days=60, max_iter=60)


@pytest.fixture(scope="module")
def drift_bench_result():
    """默认纯净温室 75 天漂移实验（纯 numpy/Ridge，无随机 HGB 训练，约 1 秒）。"""
    return run_online_conformal_and_drift_benchmark(days=75)


def test_mc_benchmark_debias_direction_and_placebo_centering(small_mc_result):
    s = small_mc_result["summary"]
    truth = float(s["theta_true"])
    # 1) 朴素 OLS 符号反转：真实通风耗能 θ_true>0，但内生天气选择使朴素估计显著为负
    assert s["naive_mc_mean_theta"] < 0.0 < truth
    assert s["naive_ci_coverage"] == 0.0
    # 2) DML 的 MC 绝对偏差远小于线性控制 OLS，RMSE 也严格更小
    assert abs(float(s["dml_mc_bias"])) < 0.5 * abs(float(s["linear_mc_bias"]))
    assert float(s["dml_mc_rmse"]) < float(s["linear_mc_rmse"])
    assert float(s["dml_abs_bias_reduction_vs_linear_pct"]) > 50.0
    # 3) 安慰剂检验 pooled 均值接近 0
    assert abs(float(s["placebo_pooled_mean_theta"])) < 0.08
    # 4) MC 汇总字段与逐次表可对账
    reps = small_mc_result["replications_table"]
    assert len(reps) == 6
    recalc_mean = float(reps["dml_theta"].mean())
    assert math.isclose(recalc_mean, float(s["dml_mc_mean_theta"]), abs_tol=1e-12)


def test_drift_benchmark_heldout_fpr_and_adaptive_absorption(drift_bench_result):
    s = drift_bench_result["summary"]
    df = drift_bench_result["drift_table"]
    # 留出纯净段经验 FPR 接近名义 α=0.10（容忍有限窗分位数误差，在 0.05–0.20 合理带内）
    fpr_on = float(s["empirical_fpr_online_clean_heldout"])
    assert 0.05 <= fpr_on <= 0.20
    # 单点 3.5σ 对 4%/6%/8% 慢漂移全盲（0 报警小时），CUSUM 累计报警小时严格多于在线保形
    assert (df["单点3.5σ后30天报警小时数"] == 0).all()
    assert (df["单点3.5σ检出延迟_h"].isna()).all()
    assert (df["CUSUM后30天报警小时数"] > df["在线保形后30天报警小时数"]).all()
    # 在线保形基线吸收盲区：窗饱和后（第 15–17 天）的报警小时数不超过漂移初期（第 1–3 天）
    assert (df["在线保形第15到17天窗饱和后报警小时数"] <= df["在线保形第1到3天报警小时数"]).all()
    # 所有漂移行从未触发单点 3.5σ（NaN 延迟在 summary 中合法转为 None）
    assert s["rep_6pct_point_delay_h"] is None


def test_offline_check_script_passes_and_negative_tamper_is_caught(tmp_path, monkeypatch):
    """正式仓库离线核验子进程退出码 0；在 tmp_path 篡改 JSON 数值后 check_existing() 必须报错（负向对照）。"""
    script = ROOT / "scripts" / "export_causal_dml_deepening.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"离线一致性核验失败：\n{proc.stdout}\n{proc.stderr}"

    sys.path.insert(0, str(ROOT / "scripts"))
    import export_causal_dml_deepening as exp_mod

    doc = json.loads(exp_mod.JSON_PATH.read_text(encoding="utf-8"))
    doc["dml"]["summary"]["dml_mc_bias"] += 0.5  # 人为注入不一致偏差
    fake_json = tmp_path / "causal_dml_deepening_results.json"
    fake_readme = tmp_path / "README.md"
    fake_json.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    fake_readme.write_text(exp_mod.README_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    # PNG 指向不存在的 tmp 路径会多报 PNG 缺失，因此 monkeypatch ROOT 让相对路径仍指向真实 docs/images
    monkeypatch.setattr(exp_mod, "ROOT", ROOT)
    monkeypatch.setattr(exp_mod, "JSON_PATH", fake_json)
    monkeypatch.setattr(exp_mod, "README_PATH", fake_readme)
    problems = exp_mod.check_existing()
    assert any("MC 偏差恒等式" in p or "不一致" in p for p in problems)
