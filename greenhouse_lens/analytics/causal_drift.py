"""因果双重机器学习（DML）偏效应估计、在线保形基线与 Page CUSUM 持续效率漂移诊断。

本模块刻意与 ``attribution.py`` 的关联性分解分开：
1. ``attribution.py`` 做观测驱动的统计关联分解（情景推演明确声明非因果）；
2. 本模块在显式已知真实结构系数 θ_true 的半合成混淆基准上（固定外生气象 X、变换独立行为与能耗噪声做 Monte Carlo 重复试验），
   验证阻塞时间序列交叉拟合（带 embargo 隔离带）DML + Newey–West HAC 能否消除内生选择偏差与遗漏非线性偏差；
3. 在纯净合成温室残差上对比单点阈值、静态保形、在线滚动保形与固定参考 Page CUSUM 对『持续效率退化（结垢/冷媒泄漏）』
   的检出延迟、报警负荷与自适应窗口基线吸收盲区。
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from greenhouse_lens.config import EXPECTED_BASELINE_FEATURES
from greenhouse_lens.data.features import add_derived_features
from greenhouse_lens.data.generator import generate_synthetic_data

Z_975 = 1.959963984540054
"""标准正态分布 0.975 分位点精确值（95% 双侧置信区间临界值）。"""


def normal_cdf(x: np.ndarray | Sequence[float] | float) -> np.ndarray | float:
    """用 Python 标准库 math.erf 计算标准正态累积分布 Φ(x)，不依赖 scipy。"""
    arr = np.asarray(x, dtype=float)
    vals = np.vectorize(lambda v: 0.5 * (1.0 + math.erf(v / math.sqrt(2.0))), otypes=[float])(arr)
    if np.ndim(x) == 0:
        return float(vals)
    return vals


def newey_west_lrv(x: Sequence[float], max_lag: int | None = None) -> float:
    """计算序列 x 的 Newey–West（Bartlett 核）长期方差 LRV = γ0 + 2 Σ_{l=1}^L w_l γ_l。

    自协方差 γ_l = (1/n) Σ_{t=l}^{n-1} (x_t − x̄)(x_{t−l} − x̄)，Bartlett 权重 w_l = 1 − l/(L+1)。
    max_lag=0 时严格退化为样本方差 s² = (1/n)Σ(x_t − x̄)²（对零均值得分即精确 White HC0 肉矩阵因子）；
    max_lag=None 时采用通用样本量经验带宽 L = floor(4·(n/100)^{2/9})。
    注意：小时级强自相关能耗序列（AR(1) φ≈0.8 时 ρ_6≈0.26）使用 n≈2000 的通用公式仅得 L≈7，截断过早会低估标准误，
    因此本模块能耗因果基准默认显式采用覆盖一个完整昼夜周期的带宽 L=24 小时（通过 hac_lag 参数显式指定）。
    """
    arr = np.asarray(x, dtype=float).ravel()
    n = int(arr.size)
    if n < 3:
        raise ValueError("长期方差估计至少需要 3 个观测点。")
    xc = arr - float(np.mean(arr))
    lrv = float(np.dot(xc, xc) / n)
    lag_cap = (
        int(max_lag) if max_lag is not None else int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    )
    lag_cap = max(0, min(lag_cap, n - 1))
    for lag in range(1, lag_cap + 1):
        weight = 1.0 - lag / float(lag_cap + 1)
        gamma_l = float(np.dot(xc[lag:], xc[:-lag]) / n)
        lrv += 2.0 * weight * gamma_l
    return max(0.0, lrv)


def _hac_se_from_scores(
    psi: np.ndarray, design_inner_product_j: float, n: int, hac_lag: int | None
) -> float:
    """由逐样本正交矩得分 ψ_i 与工具二阶矩 J=E[t_res²] 计算标准误 SE = sqrt(LRV(ψ)) / (sqrt(n)·J)。"""
    lrv = newey_west_lrv(psi, max_lag=hac_lag)
    return math.sqrt(max(lrv, 0.0)) / (math.sqrt(n) * float(design_inner_product_j))


def linear_control_ols(
    y: Sequence[float],
    t: Sequence[float],
    x: np.ndarray,
    hac_lag: int | None = 24,
) -> dict[str, float]:
    """部分线性模型 Y = θ·T + Xβ + ε 的线性 OLS 估计及 Newey–West HAC（或 hac_lag=0 的 HC0）标准误。

    当 x 为 (n, 0) 空矩阵时退化为朴素一元回归 Y = a + θ·T + e。利用 FWL 定理，
    以处理变量剔除控制变量后的正交分量 t_orth 构造逐样本得分 ψ_t = t_orth,t · e_t，保证 mean(ψ)≈0。
    """
    ya = np.asarray(y, dtype=float).ravel()
    ta = np.asarray(t, dtype=float).ravel()
    xa = np.asarray(x, dtype=float)
    n = int(ya.size)
    if ta.size != n or xa.shape[0] != n:
        raise ValueError("y、t 与 x 的样本行数必须一致。")
    u_mat = np.column_stack([xa, np.ones(n)]) if xa.shape[1] > 0 else np.ones((n, 1))
    design = np.column_stack([ta, u_mat])
    beta, *_ = np.linalg.lstsq(design, ya, rcond=None)
    resid = ya - design @ beta
    theta = float(beta[0])
    u_coef, *_ = np.linalg.lstsq(u_mat, ta, rcond=None)
    t_orth = ta - u_mat @ u_coef
    s_tt_orth = float(np.mean(t_orth**2))
    if s_tt_orth <= 1e-14:
        raise ValueError("处理变量在给定控制变量后剩余方差为 0（违反重叠条件），无法识别 θ。")
    psi = t_orth * resid
    lrv_psi = newey_west_lrv(psi, max_lag=hac_lag)
    var_theta = lrv_psi / (float(n) * (s_tt_orth**2))
    se = math.sqrt(max(var_theta, 0.0))
    r2 = float(1.0 - np.sum(resid**2) / max(np.sum((ya - np.mean(ya)) ** 2), 1e-12))
    return {
        "theta": theta,
        "se_hac": se,
        "ci_low": theta - Z_975 * se,
        "ci_high": theta + Z_975 * se,
        "r2": r2,
        "n_samples": float(n),
    }


def _blocked_oof_predict(
    x: np.ndarray,
    target: np.ndarray,
    n_splits: int,
    embargo: int,
    max_iter: int,
    max_depth: int,
    seed: int,
) -> np.ndarray:
    """按连续时间块做 K 折交叉拟合并对训练集两端施加 embargo 隔离带（杜绝跨折自相关泄漏）。"""
    n = int(target.size)
    edges = np.linspace(0, n, int(n_splits) + 1, dtype=int)
    oof = np.full(n, np.nan, dtype=float)
    all_idx = np.arange(n)
    for k in range(int(n_splits)):
        lo, hi = int(edges[k]), int(edges[k + 1])
        train_mask = (all_idx < lo - int(embargo)) | (all_idx >= hi + int(embargo))
        if int(np.sum(train_mask)) < 100:
            raise ValueError("embargo 隔离后某折训练样本不足 100 个，请减小 n_splits 或 embargo。")
        model = HistGradientBoostingRegressor(
            max_iter=int(max_iter),
            max_depth=int(max_depth),
            learning_rate=0.08,
            min_samples_leaf=30,
            early_stopping=False,
            random_state=int(seed),
        )
        model.fit(x[train_mask], target[train_mask])
        oof[lo:hi] = model.predict(x[lo:hi])
    if np.any(~np.isfinite(oof)):
        raise RuntimeError("交叉拟合存在未预测的样本块。")
    return oof


def dml_partial_linear_plr(
    y: Sequence[float],
    t: Sequence[float],
    x: np.ndarray,
    n_splits: int = 5,
    embargo: int = 24,
    max_iter: int = 120,
    max_depth: int = 3,
    seed: int = 42,
    hac_lag: int | None = 24,
) -> dict[str, float | int]:
    """部分线性模型 Y = θ·T + g(X) + ε 的 Neyman 正交化双重机器学习（DML2 交叉拟合）估计。

    步骤：在 K 个连续时间块折内，仅用隔离了 embargo 缓冲区的样本训练非线性干扰函数 E[Y|X] 与 E[T|X]，
    得到折外残差 y_res、t_res，由 FWL 闭式计算 θ_hat = Σ(t_res·y_res)/Σ(t_res²)。
    正交得分 ψ = t_res·(y_res − θ_hat·t_res) 的样本均值精确为 0（正交性自检），
    标准误对残差自相关采用 Newey–West HAC（默认带宽 hac_lag=24h，覆盖昼夜自相关）。
    """
    ya = np.asarray(y, dtype=float).ravel()
    ta = np.asarray(t, dtype=float).ravel()
    xa = np.asarray(x, dtype=float)
    n = int(ya.size)
    if ta.size != n or xa.ndim != 2 or xa.shape[0] != n or xa.shape[1] == 0:
        raise ValueError("输入维度不匹配：要求 x 为 (n, p) 且 p>=1、y/t 长度为 n。")
    if n < max(400, int(n_splits) * 50):
        raise ValueError("样本量太小，无法可靠执行带 embargo 的阻塞交叉拟合。")
    # 精确线性重叠性（positivity）预检：若 T 是 X 的精确线性组合，OLS 投影残差为 0（R²=1），
    # 树模型只会因分箱有限宽度留下伪残差，不能把这种完全共线误认为有有效重叠变异。
    xa_aug = np.column_stack([xa, np.ones(n)])
    t_lin_hat = xa_aug @ np.linalg.lstsq(xa_aug, ta, rcond=None)[0]
    sst_t = float(np.sum((ta - np.mean(ta)) ** 2))
    sse_t_lin = float(np.sum((ta - t_lin_hat) ** 2))
    if sst_t <= 1e-12 or sse_t_lin <= 1e-10 * sst_t:
        raise ValueError(
            "处理变量在给定控制变量后的重叠性（positivity）不成立（线性残差方差趋近 0），无法识别因果效应。"
        )

    with threadpool_limits(limits=1):
        y_hat = _blocked_oof_predict(xa, ya, n_splits, embargo, max_iter, max_depth, seed)
        t_hat = _blocked_oof_predict(xa, ta, n_splits, embargo, max_iter, max_depth, seed + 1)

    y_res = ya - y_hat
    t_res = ta - t_hat
    t_var_mean = float(np.mean(t_res**2))
    t_res_std = math.sqrt(t_var_mean)
    if t_res_std < 1e-6:
        raise ValueError("处理变量残差方差趋近于 0（违反重叠/positivity 条件），无法识别因果效应。")

    theta = float(np.sum(t_res * y_res) / np.sum(t_res**2))
    psi = t_res * (ya - y_hat - theta * (ta - t_hat))
    se = _hac_se_from_scores(psi, t_var_mean, n, hac_lag)
    t_r2_oof = float(1.0 - np.sum(t_res**2) / max(np.sum((ta - np.mean(ta)) ** 2), 1e-12))
    return {
        "theta": theta,
        "se_hac": float(se),
        "ci_low": float(theta - Z_975 * se),
        "ci_high": float(theta + Z_975 * se),
        "n_samples": int(n),
        "n_splits": int(n_splits),
        "embargo_h": int(embargo),
        "t_res_std": float(t_res_std),
        "t_oof_r2": t_r2_oof,
        "mean_abs_psi_orth_check": float(abs(np.mean(psi))),
    }


def _structural_g_x(out_temp: np.ndarray, solar: np.ndarray, wind: np.ndarray) -> np.ndarray:
    """半合成基准的非线性基线结构函数 g(X)：含 1.3 次采暖幂次、二次冷负荷拐点与辐照×低温交叉项。"""
    heat_term = np.maximum(0.0, 18.0 - out_temp) ** 1.3
    cool_quad = 0.045 * np.maximum(0.0, out_temp - 20.0) ** 2
    cross_term = 0.00025 * solar * np.maximum(0.0, 18.0 - out_temp)
    return 42.0 + 2.6 * heat_term + cool_quad + 0.013 * solar + cross_term + 1.1 * wind


def _simulate_t_y_given_weather(
    out_temp: np.ndarray,
    solar: np.ndarray,
    theta_true: float,
    g_x: np.ndarray,
    phi_u_t: float,
    sigma_u_t: float,
    phi_eps_y: float,
    sigma_eps_y: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """给定固定外生气象与随机数发生器，模拟内生选择处理变量 T 与结果 Y（含 AR(1) 行为与能耗噪声）。"""
    n = int(out_temp.size)
    u_t = np.empty(n, dtype=float)
    eps_y = np.empty(n, dtype=float)
    u_t[0] = float(rng.normal(0.0, sigma_u_t))
    eps_y[0] = float(rng.normal(0.0, sigma_eps_y))
    for i in range(1, n):
        u_t[i] = phi_u_t * u_t[i - 1] + float(rng.normal(0.0, sigma_u_t))
        eps_y[i] = phi_eps_y * eps_y[i - 1] + float(rng.normal(0.0, sigma_eps_y))

    # 内生选择机制：暖天/强辐射天操作员主动多开风机，T 与天气强相关且受 [0, 80] 物理开度上限截断。
    t_cmd = np.clip(15.0 + 0.05 * solar + 1.2 * (out_temp - 13.0) + u_t, 0.0, 80.0)
    y_energy = float(theta_true) * t_cmd + g_x + eps_y
    return t_cmd, y_energy


def build_semisynthetic_confounding_data(
    days: int = 90,
    theta_true: float = 0.42,
    weather_seed: int = 42,
    noise_seed: int = 1000,
    preset: str = "transition",
    phi_u_t: float = 0.8,
    sigma_u_t: float = 4.5,
    phi_eps_y: float = 0.75,
    sigma_eps_y: float = 6.0,
) -> dict[str, object]:
    """构造显式已知 θ_true 的半合成混淆结构数据（非田间实测，专用于检验因果估计器能否去偏）。

    结构方程（1000 m² 温室每小时能耗 kWh）：
    - 外生混淆 X（位于 T 的上游）：室外温度、太阳辐射、风速、hour_sin、hour_cos。
    - 处理 T = 主动通风开度上调百分点：模拟『暖天/强辐射时人为多开通风』的内生行为选择，因此 naive OLS 把
      『暖天采暖需求下降』错误归因于『开通风降温省电』，使观测相关系数符号与真实正向耗能效应 θ_true 相反。
      T = clip(15 + 0.05·solar + 1.2·(T_out−13) + u_t, 0, 80)，u_t 为 AR(1) 独立行为噪声（保证非零重叠变异）。
    - 结果 Y = θ_true·T + g(X) + ε_y：g(X) 含非线性幂次/拐点/交叉项（线性 X 控制无法完全吸收），ε_y 为 AR(1) 自相关噪声。
    weather_seed 与 noise_seed 分离：Monte Carlo 重复试验固定气象 X、只更换噪声种子，纯粹度量估计量对噪声抽样的敏感性。
    """
    if days < 30:
        raise ValueError("半合成因果基准要求 days >= 30 以保证交叉拟合样本充足。")
    raw = generate_synthetic_data(
        preset=preset, days=days, area_m2=1000.0, seed=int(weather_seed), inject_anomalies=False
    )
    df = add_derived_features(raw)
    x_cols = ["outdoor_temp_c", "solar_radiation_wm2", "wind_speed_ms", "hour_sin", "hour_cos"]
    out_temp = df["outdoor_temp_c"].to_numpy(dtype=float)
    solar = df["solar_radiation_wm2"].to_numpy(dtype=float)
    wind = df["wind_speed_ms"].to_numpy(dtype=float)
    g_x = _structural_g_x(out_temp, solar, wind)
    rng = np.random.default_rng(int(noise_seed))
    t_cmd, y_energy = _simulate_t_y_given_weather(
        out_temp, solar, float(theta_true), g_x, phi_u_t, sigma_u_t, phi_eps_y, sigma_eps_y, rng
    )
    df["causal_t_vent_delta_pct"] = t_cmd
    df["causal_y_energy_kwh"] = y_energy
    df["causal_g_x_baseline_kwh"] = g_x
    return {
        "frame": df,
        "x_cols": x_cols,
        "theta_true": float(theta_true),
        "n_hours": int(len(df)),
        "g_x": g_x,
        "out_temp": out_temp,
        "solar": solar,
        "x_matrix": df[x_cols].to_numpy(dtype=float),
        "description": "半合成因果验证基准（显式设定 θ_true、行为混淆机制与非线性 g(X)，固定气象 X 变噪声 Monte Carlo），非田间实测数据",
    }


def run_dml_confounding_benchmark(
    n_replications: int = 16,
    days: int = 90,
    theta_true: float = 0.42,
    weather_seed: int = 42,
    base_noise_seed: int = 1000,
    n_splits: int = 5,
    embargo: int = 24,
    max_iter: int = 120,
    hac_lag: int = 24,
    placebo_shifts: Sequence[int] = (168, 336, 504),
) -> dict[str, object]:
    """固定外生气象、对行为/能耗噪声做 R 次 Monte Carlo 重复试验，对比朴素 OLS、线性 OLS 与 DML 的真实偏差与覆盖率。

    为什么用 Monte Carlo 均值偏差而非单次随机种子对比：单次估计误差 = 结构偏差 + O(1/√n_eff) 抽样噪声，
    用单次点估计判定估计器优劣会把运气当方法优势。固定天气 X、变换 R 个独立噪声种子后，报告 MC 平均 θ、
    MC 偏差、跨种子经验标准差 SD、RMSE 与 95% CI 经验覆盖率（覆盖率的分辨率为 1/R）。

    安慰剂检验：对 T 做整数周长循环移位（168h/336h/504h，保持边际分布、自相关谱与周相位），
    观察无真实因果同步时估计量是否均值归零及 95% CI 覆盖 0 比例（如实报告自相关下 HAC 覆盖偏差）。
    """
    if n_replications < 2:
        raise ValueError("Monte Carlo 重复次数 n_replications 至少为 2。")
    proto = build_semisynthetic_confounding_data(
        days=days, theta_true=theta_true, weather_seed=weather_seed
    )
    out_temp: np.ndarray = proto["out_temp"]  # type: ignore[assignment]
    solar: np.ndarray = proto["solar"]  # type: ignore[assignment]
    wind: np.ndarray = proto["frame"]["wind_speed_ms"].to_numpy(dtype=float)  # type: ignore[index]
    x: np.ndarray = proto["x_matrix"]  # type: ignore[assignment]
    n = int(len(out_temp))
    truth = float(theta_true)
    g_x = _structural_g_x(out_temp, solar, wind)

    est_keys = ("naive", "lin", "dml")
    est_names = {
        "naive": "朴素一元OLS(Y~T，无控制)",
        "lin": "线性控制OLS(Y~T+线性X)",
        "dml": "阻塞交叉拟合DML(HGB+HAC)",
    }
    theta_acc: dict[str, list[float]] = {k: [] for k in est_keys}
    se_acc: dict[str, list[float]] = {k: [] for k in est_keys}
    cov_acc: dict[str, list[bool]] = {k: [] for k in est_keys}
    t_res_sd_list: list[float] = []
    t_oof_r2_list: list[float] = []
    rep_rows: list[dict[str, object]] = []

    placebo_shift_th: dict[int, list[float]] = {int(s): [] for s in placebo_shifts}
    placebo_shift_cov: dict[int, list[bool]] = {int(s): [] for s in placebo_shifts}

    for r in range(int(n_replications)):
        rng = np.random.default_rng(int(base_noise_seed) + r)
        t_vec, y_vec = _simulate_t_y_given_weather(
            out_temp, solar, truth, g_x, 0.8, 4.5, 0.75, 6.0, rng
        )
        en = linear_control_ols(y_vec, t_vec, np.zeros((n, 0)), hac_lag=hac_lag)
        el = linear_control_ols(y_vec, t_vec, x, hac_lag=hac_lag)
        ed = dml_partial_linear_plr(
            y_vec,
            t_vec,
            x,
            n_splits=n_splits,
            embargo=embargo,
            max_iter=max_iter,
            seed=42 + r,
            hac_lag=hac_lag,
        )
        t_res_sd_list.append(float(ed["t_res_std"]))
        t_oof_r2_list.append(float(ed["t_oof_r2"]))
        row_r: dict[str, object] = {"噪声重复序号r": r, "真实θ": truth}
        for key, est in (("naive", en), ("lin", el), ("dml", ed)):
            th = float(est["theta"])
            lo, hi = float(est["ci_low"]), float(est["ci_high"])
            theta_acc[key].append(th)
            se_acc[key].append(float(est["se_hac"]))
            cov_acc[key].append(bool(lo <= truth <= hi))
            row_r[f"{key}_theta"] = th
            row_r[f"{key}_se"] = float(est["se_hac"])
            row_r[f"{key}_covers"] = bool(lo <= truth <= hi)
        rep_rows.append(row_r)

        for sh in placebo_shifts:
            shi = int(sh) % n
            ep = dml_partial_linear_plr(
                y_vec,
                np.roll(t_vec, shi),
                x,
                n_splits=n_splits,
                embargo=embargo,
                max_iter=max_iter,
                seed=800 + r + shi,
                hac_lag=hac_lag,
            )
            placebo_shift_th[shi].append(float(ep["theta"]))
            placebo_shift_cov[shi].append(bool(float(ep["ci_low"]) <= 0.0 <= float(ep["ci_high"])))

    table_rows: list[dict[str, object]] = []
    summary_stats: dict[str, dict[str, float]] = {}
    for key in est_keys:
        arr = np.asarray(theta_acc[key], dtype=float)
        mc_mean = float(np.mean(arr))
        bias = mc_mean - truth
        sd = float(np.std(arr, ddof=1))
        rmse = float(math.sqrt(np.mean((arr - truth) ** 2)))
        cov = float(np.mean(cov_acc[key]))
        summary_stats[key] = {
            "mean": mc_mean,
            "bias": bias,
            "sd": sd,
            "rmse": rmse,
            "coverage": cov,
        }
        rep0_th = theta_acc[key][0]
        rep0_se = se_acc[key][0]
        table_rows.append(
            {
                "估计方法": est_names[key],
                "MC平均θ": mc_mean,
                "真实θ": truth,
                "MC偏差(均值−真值)": bias,
                "MC绝对偏差": abs(bias),
                "跨种子经验SD": sd,
                "平均HAC标准误": float(np.mean(se_acc[key])),
                "MC_RMSE": rmse,
                "95%CI经验覆盖率": cov,
                "单次代表性θ(r=0)": rep0_th,
                "单次代表性95%CI下限": rep0_th - Z_975 * rep0_se,
                "单次代表性95%CI上限": rep0_th + Z_975 * rep0_se,
            }
        )
    est_table = pd.DataFrame(table_rows)

    pl_rows: list[dict[str, object]] = []
    all_pl_th: list[float] = []
    all_pl_cov: list[bool] = []
    for shi in placebo_shift_th:
        arr = np.asarray(placebo_shift_th[shi], dtype=float)
        cov = float(np.mean(placebo_shift_cov[shi]))
        all_pl_th.extend(float(v) for v in arr)
        all_pl_cov.extend(bool(v) for v in placebo_shift_cov[shi])
        pl_rows.append(
            {
                "循环移位小时shift_h": shi,
                "重复次数": int(n_replications),
                "安慰剂平均θ": float(np.mean(arr)),
                "安慰剂θ标准差": float(np.std(arr, ddof=1)),
                "安慰剂平均绝对θ": float(np.mean(np.abs(arr))),
                "95%CI覆盖0比例": cov,
            }
        )
    placebo_df = pd.DataFrame(pl_rows)
    rep_df = pd.DataFrame(rep_rows)

    nb = summary_stats["naive"]["bias"]
    lb = summary_stats["lin"]["bias"]
    db = summary_stats["dml"]["bias"]
    nrmse = summary_stats["naive"]["rmse"]
    lrmse = summary_stats["lin"]["rmse"]
    drmse = summary_stats["dml"]["rmse"]
    summary = {
        "data_nature": str(proto["description"]),
        "mc_design": "固定气象 X（weather_seed 固定）+ R 个独立 AR(1) 噪声种子 Monte Carlo 重复；HGB 固定 random_state 保证确定性",
        "theta_true": truth,
        "n_hours": int(n),
        "days": int(days),
        "n_replications": int(n_replications),
        "hac_lag_hours": int(hac_lag),
        "embargo_h": int(embargo),
        "n_splits": int(n_splits),
        "max_iter_hgb": int(max_iter),
        "naive_mc_mean_theta": summary_stats["naive"]["mean"],
        "linear_mc_mean_theta": summary_stats["lin"]["mean"],
        "dml_mc_mean_theta": summary_stats["dml"]["mean"],
        "naive_mc_bias": nb,
        "linear_mc_bias": lb,
        "dml_mc_bias": db,
        "naive_mc_rmse": nrmse,
        "linear_mc_rmse": lrmse,
        "dml_mc_rmse": drmse,
        "naive_ci_coverage": summary_stats["naive"]["coverage"],
        "linear_ci_coverage": summary_stats["lin"]["coverage"],
        "dml_ci_coverage": summary_stats["dml"]["coverage"],
        "dml_abs_bias_reduction_vs_linear_pct": (1.0 - abs(db) / max(abs(lb), 1e-12)) * 100.0,
        "dml_abs_bias_reduction_vs_naive_pct": (1.0 - abs(db) / max(abs(nb), 1e-12)) * 100.0,
        "dml_rmse_reduction_vs_linear_pct": (1.0 - drmse / lrmse) * 100.0,
        "dml_rmse_reduction_vs_naive_pct": (1.0 - drmse / nrmse) * 100.0,
        "mean_overlap_t_res_std": float(np.mean(t_res_sd_list)),
        "mean_t_oof_r2_explained_by_weather": float(np.mean(t_oof_r2_list)),
        "placebo_pooled_n_estimates": len(all_pl_th),
        "placebo_pooled_mean_theta": float(np.mean(all_pl_th)),
        "placebo_pooled_sd_theta": float(np.std(all_pl_th, ddof=1)),
        "placebo_pooled_ci_covers_zero_share": float(np.mean(all_pl_cov)),
    }
    return {
        "estimator_table": est_table,
        "placebo_table": placebo_df,
        "replications_table": rep_df,
        "summary": summary,
    }


def online_conformal_upper_thresholds(
    residuals: Sequence[float],
    alpha: float = 0.10,
    window_h: int = 336,
    min_periods: int = 48,
) -> np.ndarray:
    """在线滚动保形单侧上限（严格因果：第 t 小时阈值只由 r[max(0,t−W) : t] 决定，绝不含 r_t 本身）。

    对窗口内 m 个历史残差，取次序 k = min(m, max(1, ceil((m+1)·(1−α) − 1e-12))) 的升序第 k 个次序统计量。
    前 min_periods 小时预热期返回 NaN（未攒够校准样本不输出阈值、不判报警）。
    """
    r = np.asarray(residuals, dtype=float).ravel()
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("显著性水平 alpha 必须位于 (0,1) 内。")
    w = int(window_h)
    if w < 10:
        raise ValueError("滚动窗口 window_h 必须 >= 10 小时。")
    mp = max(1, min(int(min_periods), w))
    out = np.full(r.size, np.nan, dtype=float)
    for t in range(mp, r.size):
        past = r[max(0, t - w) : t]
        m = int(past.size)
        k = min(m, max(1, int(math.ceil((m + 1) * (1.0 - alpha) - 1e-12))))
        out[t] = float(np.partition(past, k - 1)[k - 1])
    return out


def static_conformal_upper_thresholds(
    residuals: Sequence[float],
    alpha: float = 0.10,
    cal_start_h: int = 0,
    cal_end_h: int = 672,
) -> tuple[np.ndarray, float]:
    """静态保形上限：只在校准区间 [cal_start_h, cal_end_h) 上算一次固定阈值 q_static，之后不再更新。

    校准区间内部返回 NaN（禁止拿校准样本自身测试覆盖率）；区间外输出常数 q_static。
    """
    r = np.asarray(residuals, dtype=float).ravel()
    lo, hi = int(cal_start_h), int(cal_end_h)
    if not 0.0 < float(alpha) < 1.0 or not (0 <= lo < hi - 20 <= r.size - 1):
        raise ValueError("alpha 或校准区间 [cal_start_h, cal_end_h) 不合法。")
    cal = np.sort(r[lo:hi])
    m = int(cal.size)
    k = min(m, max(1, int(math.ceil((m + 1) * (1.0 - alpha) - 1e-12))))
    q = float(cal[k - 1])
    out = np.full(r.size, np.nan, dtype=float)
    out[lo:] = q
    out[lo:hi] = np.nan
    return out, q


def page_cusum_upper(
    residuals: Sequence[float],
    ref_mu: float,
    ref_sigma: float,
    target_shift_sigma: float = 0.8,
    h: float = 6.5,
) -> dict[str, object]:
    """固定参考基准的 Page 单侧 CUSUM 持续向上漂移检测（检出能耗效率持续退化）。

    z_t = (r_t − μ_ref)/σ_ref（μ_ref、σ_ref 必须由干净参考段计算后显式传入）；
    松弛参数 k = target_shift_sigma / 2（经典 SPC 半信号设计：对大小为 target_shift_sigma·σ 的均值漂移最优），
    C_0 = 0，C_t = max(0, C_{t−1} + z_t − k)，C_t >= h 触发当前小时信号，alarm_latched 记录触发后锁存状态。
    所有输入均为残差本身与固定参数，不接收任何漂移起点或未来信息。
    """
    r = np.asarray(residuals, dtype=float).ravel()
    if float(ref_sigma) <= 0.0 or float(h) <= 0.0 or float(target_shift_sigma) <= 0.0:
        raise ValueError("ref_sigma、target_shift_sigma 与 h 必须为正。")
    k_slack = 0.5 * float(target_shift_sigma)
    z = (r - float(ref_mu)) / float(ref_sigma)
    n = int(z.size)
    c = np.empty(n, dtype=float)
    sig = np.empty(n, dtype=bool)
    latch = np.empty(n, dtype=bool)
    cur = 0.0
    latched = False
    first_idx: int | None = None
    for t in range(n):
        cur = max(0.0, cur + float(z[t]) - k_slack)
        c[t] = cur
        on = cur >= float(h)
        sig[t] = on
        if on:
            latched = True
            if first_idx is None:
                first_idx = t
        latch[t] = latched
    return {
        "cusum": c,
        "signal_active": sig,
        "alarm_latched": latch,
        "first_alarm_index": first_idx,
        "k_slack": float(k_slack),
        "h": float(h),
        "n_signal_hours": int(np.sum(sig)),
    }


def cusum_exact_arl0_markov_chain(
    k_slack: float = 0.5, h: float = 5.0, n_states: int = 500
) -> float:
    """用离散状态马尔可夫链精确线性方程 (I − Q)L = 1 求解 Page CUSUM 受控内平均运行长度 ARL0。

    对 Z_t ~ i.i.d. N(0,1)，状态网格 s_i = i·w（i=0..m−1，w=h/m）：C' = max(0, s + Z − k)，
    需满足 Z = v − s + k（注意 '+k'，切勿写成 '−k'）。非吸收区间划分：状态 0 吸收 v ≤ w/2（含负值归零截断），
    状态 j≥1 吸收 ((j−0.5)w, (j+0.5)w]，剩余概率 1 − Σ_j Q_{i,j} 全部流入吸收态 C' ≥ h（不做行归一化！）。
    """
    m = int(n_states)
    if m < 50 or float(h) <= 0.0 or float(k_slack) <= 0.0:
        raise ValueError("要求 n_states >= 50、k_slack > 0、h > 0。")
    w = float(h) / m
    upper_bin_edges = (np.arange(m, dtype=float) + 0.5) * w
    p_mat = np.empty((m, m), dtype=float)
    for i in range(m):
        s_i = i * w
        z_edges = upper_bin_edges - s_i + float(k_slack)
        cdf_s = np.asarray(normal_cdf(z_edges), dtype=float)
        p_mat[i, 0] = cdf_s[0]
        if m > 1:
            p_mat[i, 1:] = cdf_s[1:] - cdf_s[:-1]
    # 注意：低状态直达 h 的单步吸收概率可达 1e-17 量级，在 float64 中 cdf 相减恰好等于 1 属正常下溢，
    # 只需保证 p_mat 非负、行和不超过 1（容差 1e-12），且禁止做任何行归一化（归一化会抹掉吸收态！）。
    p_mat = np.clip(p_mat, 0.0, 1.0)
    row_sums = np.sum(p_mat, axis=1)
    if np.any(row_sums > 1.0 + 1e-12):
        raise ValueError("构造的吸收马尔可夫转移矩阵行和超过 1，请检查参数。")
    l_vec = np.linalg.solve(np.eye(m) - p_mat, np.ones(m, dtype=float))
    return float(l_vec[0])


def cusum_monte_carlo_arl0(
    k_slack: float = 0.5,
    h: float = 5.0,
    n_rep: int = 400,
    max_len: int = 50000,
    seed: int = 2026,
) -> dict[str, float | int]:
    """蒙特卡洛仿真标准正态受控输入下的 Page CUSUM 平均运行长度 ARL0（向量化并行轨迹）。"""
    rng = np.random.default_rng(int(seed))
    states = np.zeros(int(n_rep), dtype=float)
    first_hit = np.full(int(n_rep), np.nan, dtype=float)
    remaining = np.ones(int(n_rep), dtype=bool)
    for t in range(1, int(max_len) + 1):
        z = rng.standard_normal(int(n_rep))
        states = np.maximum(0.0, states + z - float(k_slack))
        hit_now = remaining & (states >= float(h))
        first_hit[hit_now] = float(t)
        remaining[hit_now] = False
        if not np.any(remaining):
            break
    uncensored = first_hit[np.isfinite(first_hit)]
    return {
        "arl0_mc_mean_uncensored_only": float(np.mean(uncensored))
        if uncensored.size
        else float("nan"),
        "arl0_mc_std_uncensored_only": float(np.std(uncensored, ddof=1))
        if uncensored.size > 1
        else 0.0,
        "n_rep": int(n_rep),
        "n_censored": int(np.sum(~np.isfinite(first_hit))),
    }


def _count_episodes(flags: Sequence[bool], start: int, end: int) -> int:
    """统计布尔信号序列在 [start, end) 内的上升沿（独立报警事件次数，持续亮灯只算一次）。"""
    lo, hi = max(0, int(start)), min(len(flags), int(end))
    if hi <= lo:
        return 0
    seg = np.asarray(flags[lo:hi], dtype=bool)
    prev = bool(flags[lo - 1]) if lo > 0 else False
    cnt = 0
    for val in seg:
        if val and not prev:
            cnt += 1
        prev = bool(val)
    return cnt


def _first_hit_delay(flag: np.ndarray, start: int, end: int) -> float:
    """计算信号首次在 [start, end) 内为 True 的相对小时延迟；从未触发返回 math.nan（序列化时转为 null）。"""
    idx = np.flatnonzero(np.asarray(flag[start:end], dtype=bool))
    return float(idx[0]) if idx.size else math.nan


def _nan_to_none(obj: object) -> object:
    """递归把浮点 NaN/Inf 转为 None，保证 json.dump 写出合法 JSON（不出现 NaN 字面量）。"""
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_nan_to_none(v) for v in obj]
    return obj


def run_online_conformal_and_drift_benchmark(
    days: int = 75,
    alpha: float = 0.10,
    window_h: int = 336,
    target_shift_sigma: float = 0.8,
    h_cusum: float = 6.5,
    drift_fracs: Sequence[float] = (0.04, 0.06, 0.08),
    seed: int = 42,
) -> dict[str, object]:
    """在 P3 纯净合成温室数据上分离【训练/校准/纯净测试/漂移测试】互不重叠时段评估监测方法。

    时间轴（默认 days=75）：
    - [0, 14天)：因果基线 Ridge 训练集（只用前 14 天拟合 EXPECTED_BASELINE_FEATURES 外生期望特征，基线权重之后冻结）。
    - [14天, 28天)：干净参考窗 → 静态保形分位阈值 q_st、CUSUM 固定参考 μ_ref/σ_ref。
    - [28天, 42天)：严格留出纯净测试段（14 天，无注入异常）→ 测量各方法经验虚警率（FPR）与 CUSUM 独立误报次数。
    - [42天, 72天)：漂移测试段，自第 42 天 t_drift_start=1008h 注入占基线预期能耗 (4%, 6%, 8%) 的持续偏移
      （前 24h 线性爬升后保持 30 天平台），显式标注为人工注入；真值起点 t_drift_start 只用于事后统计延迟，绝不输入检测器。
    同时给出 CUSUM (k, h) 参数前沿表和马尔可夫链 vs 蒙特卡洛 i.i.d. ARL0 交叉核验，并如实展示自相关下 i.i.d. ARL0 偏乐观。
    """
    df = add_derived_features(
        generate_synthetic_data(
            preset="transition", days=days, area_m2=1000.0, seed=seed, inject_anomalies=False
        )
    )
    n = len(df)
    ref_lo, ref_hi = 14 * 24, 28 * 24
    clean_lo, clean_hi = 28 * 24, 42 * 24
    t_drift_start = 42 * 24
    follow_h = 30 * 24
    end_follow = min(n, t_drift_start + follow_h)
    if n < t_drift_start + follow_h:
        raise ValueError(
            f"days={days} 太短，至少需要 72 天（{t_drift_start + follow_h} 小时）以覆盖 30 天漂移后随访。"
        )

    xb = df[EXPECTED_BASELINE_FEATURES].to_numpy(dtype=float)
    yb = df["energy_total_kwh"].to_numpy(dtype=float)
    with threadpool_limits(limits=1):
        pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=5.0))])
        pipe.fit(xb[:ref_lo], yb[:ref_lo])
        yhat = pipe.predict(xb)
    resid = yb - yhat

    q_on_clean = online_conformal_upper_thresholds(
        resid, alpha=alpha, window_h=window_h, min_periods=48
    )
    q_st_clean, q_st_val = static_conformal_upper_thresholds(
        resid, alpha=alpha, cal_start_h=ref_lo, cal_end_h=ref_hi
    )
    ref_mu = float(np.mean(resid[ref_lo:ref_hi]))
    ref_sigma = float(np.std(resid[ref_lo:ref_hi], ddof=1))

    clean_on = q_on_clean[clean_lo:clean_hi]
    clean_st = q_st_clean[clean_lo:clean_hi]
    clean_on_valid = np.isfinite(clean_on)
    fpr_online_clean = float(
        np.mean(resid[clean_lo:clean_hi][clean_on_valid] > clean_on[clean_on_valid])
    )
    fpr_static_clean = float(np.mean(resid[clean_lo:clean_hi] > clean_st))
    cu_base = page_cusum_upper(
        resid, ref_mu=ref_mu, ref_sigma=ref_sigma, target_shift_sigma=target_shift_sigma, h=h_cusum
    )
    clean_cu_episodes = _count_episodes(
        np.asarray(cu_base["signal_active"], dtype=bool), clean_lo, clean_hi
    )
    clean_point_hits = int(np.sum(((resid - ref_mu) / ref_sigma > 3.5)[clean_lo:clean_hi]))

    frontier_rows: list[dict[str, object]] = []
    for tsig_f, h_f in ((0.6, 5.0), (0.6, 6.0), (0.8, 6.5), (1.0, 8.0)):
        k_f = 0.5 * float(tsig_f)
        sig_clean_f = np.asarray(
            page_cusum_upper(resid, ref_mu, ref_sigma, target_shift_sigma=tsig_f, h=h_f)[
                "signal_active"
            ],
            dtype=bool,
        )
        ep_clean_f = _count_episodes(sig_clean_f, clean_lo, clean_hi)
        mk_arl_f = cusum_exact_arl0_markov_chain(k_slack=k_f, h=h_f, n_states=300)
        delays_f: list[float] = []
        hits_f: list[int] = []
        for frac in drift_fracs:
            r_inj_f = resid.copy()
            ramp_f = np.minimum(1.0, np.arange(n - t_drift_start, dtype=float) / 24.0)
            r_inj_f[t_drift_start:] += float(frac) * yhat[t_drift_start:] * ramp_f
            sig_f = np.asarray(
                page_cusum_upper(r_inj_f, ref_mu, ref_sigma, target_shift_sigma=tsig_f, h=h_f)[
                    "signal_active"
                ],
                dtype=bool,
            )
            delays_f.append(_first_hit_delay(sig_f, t_drift_start, end_follow))
            hits_f.append(int(np.sum(sig_f[t_drift_start:end_follow])))
        fr_row: dict[str, object] = {
            "target_shift_sigma": float(tsig_f),
            "k_slack": float(k_f),
            "h": float(h_f),
            "iid马尔可夫链ARL0_h": float(mk_arl_f),
            "纯净期14天独立误报次数": int(ep_clean_f),
        }
        for frac_i, delay_i, hit_i in zip(drift_fracs, delays_f, hits_f, strict=True):
            label_pct = f"{float(frac_i) * 100:.0f}%"
            fr_row[f"{label_pct}漂移检出延迟_h"] = delay_i
            fr_row[f"{label_pct}漂移30天报警小时数"] = int(hit_i)
        frontier_rows.append(fr_row)
    frontier_df = pd.DataFrame(frontier_rows)

    arl_checks: dict[str, dict[str, float | int]] = {}
    for label, k_val, h_val in (
        ("chosen", 0.5 * target_shift_sigma, h_cusum),
        ("reference_k0.5_h5.0", 0.5, 5.0),
    ):
        mk_v = cusum_exact_arl0_markov_chain(k_slack=k_val, h=h_val, n_states=500)
        mc_v = cusum_monte_carlo_arl0(k_slack=k_val, h=h_val, n_rep=400, max_len=50000, seed=2026)
        mc_mean = float(mc_v["arl0_mc_mean_uncensored_only"])
        arl_checks[label] = {
            "k_slack": float(k_val),
            "h": float(h_val),
            "arl0_markov_chain_h": float(mk_v),
            "arl0_monte_carlo_mean_uncensored_h": mc_mean,
            "rel_diff_mc_vs_markov_pct": (mc_mean / mk_v - 1.0) * 100.0,
            "mc_n_censored": int(mc_v["n_censored"]),
        }

    drift_rows: list[dict[str, object]] = []
    rep_frac = float(drift_fracs[1]) if len(drift_fracs) > 1 else float(drift_fracs[0])
    detail_curves: dict[str, list[float]] = {}
    for frac in drift_fracs:
        f = float(frac)
        ramp = np.minimum(1.0, np.arange(n - t_drift_start, dtype=float) / 24.0)
        r_inj = resid.copy()
        r_inj[t_drift_start:] += f * yhat[t_drift_start:] * ramp

        cu = page_cusum_upper(
            r_inj,
            ref_mu=ref_mu,
            ref_sigma=ref_sigma,
            target_shift_sigma=target_shift_sigma,
            h=h_cusum,
        )
        cu_sig = np.asarray(cu["signal_active"], dtype=bool)
        point_sig = ((r_inj - ref_mu) / ref_sigma) > 3.5
        q_st_inj, _ = static_conformal_upper_thresholds(
            r_inj, alpha=alpha, cal_start_h=ref_lo, cal_end_h=ref_hi
        )
        st_sig = np.isfinite(q_st_inj) & (r_inj > q_st_inj)
        q_on_inj = online_conformal_upper_thresholds(
            r_inj, alpha=alpha, window_h=window_h, min_periods=48
        )
        on_sig = np.isfinite(q_on_inj) & (r_inj > q_on_inj)

        on_d1_3 = int(np.sum(on_sig[t_drift_start : t_drift_start + 72]))
        on_d15_17 = int(np.sum(on_sig[t_drift_start + 14 * 24 : t_drift_start + 17 * 24]))
        on_d28_30 = int(np.sum(on_sig[end_follow - 72 : end_follow]))
        cusum_post_hits = int(np.sum(cu_sig[t_drift_start:end_follow]))

        drift_rows.append(
            {
                "注入漂移幅度占预期能耗比例": f,
                "CUSUM检出延迟_h": _first_hit_delay(cu_sig, t_drift_start, end_follow),
                "单点3.5σ检出延迟_h": _first_hit_delay(point_sig, t_drift_start, end_follow),
                "静态保形检出延迟_h": _first_hit_delay(st_sig, t_drift_start, end_follow),
                "在线保形检出延迟_h": _first_hit_delay(on_sig, t_drift_start, end_follow),
                "CUSUM后30天报警小时数": cusum_post_hits,
                "单点3.5σ后30天报警小时数": int(np.sum(point_sig[t_drift_start:end_follow])),
                "静态保形后30天报警小时数": int(np.sum(st_sig[t_drift_start:end_follow])),
                "在线保形后30天报警小时数": int(np.sum(on_sig[t_drift_start:end_follow])),
                "在线保形第1到3天报警小时数": on_d1_3,
                "在线保形第15到17天窗饱和后报警小时数": on_d15_17,
                "在线保形第28到30天报警小时数": on_d28_30,
                "在线保形窗饱和后日均报警小时": on_d15_17 / 3.0,
                "名义α理论日均报警小时": float(alpha) * 24.0,
                "CUSUM纯净期14天独立误报次数": clean_cu_episodes,
            }
        )
        if abs(f - rep_frac) < 1e-12:
            sl = slice(t_drift_start - 7 * 24, end_follow)
            hrs_rel = np.arange(t_drift_start - 7 * 24, end_follow, dtype=float) - float(
                t_drift_start
            )
            n_pts = int(len(hrs_rel))
            detail_curves = {
                "hours_relative_to_drift_start": [float(v) for v in hrs_rel],
                "residual_kwh": [float(v) for v in r_inj[sl]],
                "online_conformal_threshold_kwh": [
                    (float(v) if math.isfinite(v) else 0.0) for v in q_on_inj[sl]
                ],
                "static_conformal_threshold_kwh": [float(q_st_val) for _ in range(n_pts)],
                "cusum_value": [float(v) for v in np.asarray(cu["cusum"])[sl]],
                "cusum_h_line": [float(h_cusum) for _ in range(n_pts)],
                "point_z_threshold_kwh": [float(ref_mu + 3.5 * ref_sigma) for _ in range(n_pts)],
            }

    drift_table = pd.DataFrame(drift_rows)
    row_6pct = drift_table.loc[(drift_table["注入漂移幅度占预期能耗比例"] - 0.06).abs() < 1e-9]
    row6 = row_6pct.iloc[0] if len(row_6pct) else drift_table.iloc[0]
    summary = {
        "data_nature": "内置合成演示温室数据（inject_anomalies=False 纯净物理仿真）+ 第42天起人工注入持续效率偏移，非田间实测",
        "alpha_nominal": float(alpha),
        "heldout_clean_window_days": "第28–42天（14天=336小时，所有阈值参数均未在该段调优）",
        "empirical_fpr_online_clean_heldout": fpr_online_clean,
        "empirical_fpr_static_clean_heldout": fpr_static_clean,
        "abs_dev_online_fpr_vs_alpha": abs(fpr_online_clean - float(alpha)),
        "abs_dev_static_fpr_vs_alpha": abs(fpr_static_clean - float(alpha)),
        "clean_point_3p5_sigma_false_hits_14d": clean_point_hits,
        "clean_cusum_independent_alarm_episodes_14d": clean_cu_episodes,
        "clean_cusum_active_hours_14d": int(
            np.sum(np.asarray(cu_base["signal_active"], dtype=bool)[clean_lo:clean_hi])
        ),
        "ref_resid_mu_kwh": ref_mu,
        "ref_resid_sigma_kwh": ref_sigma,
        "static_conformal_q_kwh": float(q_st_val),
        "target_shift_sigma_cusum": float(target_shift_sigma),
        "k_slack_cusum": float(0.5 * target_shift_sigma),
        "h_cusum": float(h_cusum),
        "t_drift_start_hour": int(t_drift_start),
        "follow_up_hours": int(end_follow - t_drift_start),
        "baseline_train_r2_first_14d": float(pipe.score(xb[:ref_lo], yb[:ref_lo])),
        "arl0_verification": arl_checks,
        "rep_6pct_cusum_delay_h": _nan_to_none(float(row6["CUSUM检出延迟_h"])),
        "rep_6pct_point_delay_h": _nan_to_none(float(row6["单点3.5σ检出延迟_h"])),
        "rep_6pct_online_conf_delay_h": _nan_to_none(float(row6["在线保形检出延迟_h"])),
        "rep_6pct_cusum_post_hits": int(row6["CUSUM后30天报警小时数"]),
        "rep_6pct_point_post_hits": int(row6["单点3.5σ后30天报警小时数"]),
        "rep_6pct_online_conf_post_hits": int(row6["在线保形后30天报警小时数"]),
        "rep_6pct_online_conf_saturated_hits_72h": int(
            row6["在线保形第15到17天窗饱和后报警小时数"]
        ),
    }
    return {
        "drift_table": drift_table,
        "frontier_table": frontier_df,
        "summary": _nan_to_none(summary),
        "detail_curves": detail_curves,
        "clean_slice_hours": [int(clean_lo), int(clean_hi)],
    }


def run_causal_and_drift_suite(
    dml_replications: int = 16,
    dml_days: int = 90,
    drift_days: int = 75,
    theta_true: float = 0.42,
    weather_seed: int = 42,
    max_iter_dml: int = 120,
) -> dict[str, object]:
    """统一入口：顺序执行 DML 因果去偏 Monte Carlo 基准与在线保形/持续漂移基准，返回完整可序列化结果。"""
    dml_res = run_dml_confounding_benchmark(
        n_replications=dml_replications,
        days=dml_days,
        theta_true=theta_true,
        weather_seed=weather_seed,
        max_iter=max_iter_dml,
    )
    drift_res = run_online_conformal_and_drift_benchmark(days=drift_days, seed=weather_seed)
    return {"dml": dml_res, "drift": drift_res}
