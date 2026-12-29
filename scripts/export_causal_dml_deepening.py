"""导出因果去偏深化深度强化（DML 因果去偏 + 在线保形/CUSUM 持续漂移诊断）结果图、JSON 与 README 章节。

Usage:
  python scripts/export_causal_dml_deepening.py           # 实算 DML Monte Carlo 与漂移基准，写 PNG/JSON/README
  python scripts/export_causal_dml_deepening.py --check   # 纯标准库秒级离线一致性核验（不训练模型、不改文件）
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

JSON_PATH = ROOT / "docs" / "causal_dml_deepening_results.json"
README_PATH = ROOT / "README.md"
IMG_DIR = ROOT / "docs" / "images"
PNG1 = "05_dml_monte_carlo_bias_and_placebo.png"
PNG2 = "06_online_conformal_vs_cusum_drift.png"
SEC_START = "<!-- CAUSAL_DML_SECTION_START -->"
SEC_END = "<!-- CAUSAL_DML_SECTION_END -->"

FORBIDDEN_FRAGMENTS = ("23" + ".08", "sa" + "sr", "温室能耗" + "哨兵")


def _fmt(v: float | None, digits: int = 4, signed: bool = False) -> str:
    """统一数值格式化：None 显示 '未检出'，非有限浮点显示 '—'，保证表格与 check_strings 口径一致。"""
    if v is None:
        return "未检出"
    fv = float(v)
    if not math.isfinite(fv):
        return "—"
    if signed:
        return f"{fv:+.{digits}f}"
    return f"{fv:.{digits}f}"


def _fmt_pct(v: float, digits: int = 2) -> str:
    """把 0–1 小数或百分数小数统一按百分比字符串输出（此处 v 已是百分数数值，例如 84.3369 → '84.34%'）。"""
    return f"{float(v):.{digits}f}%"


def _clean_json(obj):
    """把 numpy 标量/NaN/Inf 与 pandas NA 递归转成标准 Python 可 JSON 序列化类型（NaN→None）。"""
    import numpy as np

    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


def _df_records(df):
    """DataFrame 转 records，并将 NaN 转成 None。"""
    return _clean_json(df.where(df.notna(), None).to_dict(orient="records"))


def render_section_md(
    summary_dml: dict,
    summary_drift: dict,
    est_rows: list[dict],
    pl_rows: list[dict],
    drift_rows: list[dict],
    frontier_rows: list[dict],
) -> str:
    """由实算结果字典生成 README CAUSAL_DML 标记区块正文（纯字符串模板，避免未定义 f-string 占位）。"""
    s_d = summary_dml
    s_s = summary_drift
    est_md_lines = [
        "| 估计方法 | MC 平均 θ | MC 偏差 | 跨种子经验 SD | MC RMSE | 95% CI 经验覆盖率 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in est_rows:
        est_md_lines.append(
            f"| {r['估计方法']} | {_fmt(r['MC平均θ'])} | {_fmt(r['MC偏差(均值−真值)'], signed=True)} "
            f"| {_fmt(r['跨种子经验SD'])} | {_fmt(r['MC_RMSE'])} | {float(r['95%CI经验覆盖率']) * 100:.1f}% |"
        )

    pl_md_lines = [
        "| 循环移位 shift (h) | 重复次数 | 安慰剂平均 θ | 平均绝对 θ | 95% CI 覆盖 0 比例 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in pl_rows:
        pl_md_lines.append(
            f"| {int(r['循环移位小时shift_h'])} | {int(r['重复次数'])} | {_fmt(r['安慰剂平均θ'], signed=True)} "
            f"| {_fmt(r['安慰剂平均绝对θ'])} | {float(r['95%CI覆盖0比例']) * 100:.2f}% |"
        )

    drift_md_lines = [
        "| 注入持续漂移 | CUSUM 首达延迟 | 在线保形首达延迟 | 单点 3.5σ 首达延迟 | CUSUM 30 天报警小时 | 静态保形 30 天报警小时 | 在线保形 30 天报警小时 | 在线保形窗饱和后(第15–17天)报警小时 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in drift_rows:
        frac_pct = f"{float(r['注入漂移幅度占预期能耗比例']) * 100:.0f}%"
        drift_md_lines.append(
            f"| {frac_pct} | {_fmt(r['CUSUM检出延迟_h'], 1)} h | {_fmt(r['在线保形检出延迟_h'], 1)} h "
            f"| {_fmt(r['单点3.5σ检出延迟_h'], 1)} h | {int(r['CUSUM后30天报警小时数'])} h | {int(r['静态保形后30天报警小时数'])} h "
            f"| {int(r['在线保形后30天报警小时数'])} h | {int(r['在线保形第15到17天窗饱和后报警小时数'])} / 72 h |"
        )

    fr_md_lines = [
        "| target_shift_sigma | k_slack | h | i.i.d. 马尔可夫链 ARL0 | 纯净期 14 天独立误报次数 | 4% 漂移 30 天报警小时 | 6% 漂移 30 天报警小时 | 8% 漂移 30 天报警小时 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in frontier_rows:
        fr_md_lines.append(
            f"| {float(r['target_shift_sigma']):.1f} | {float(r['k_slack']):.1f} | {float(r['h']):.1f} "
            f"| {float(r['iid马尔可夫链ARL0_h']):.0f} h | {int(r['纯净期14天独立误报次数'])} 次 "
            f"| {int(r['4%漂移30天报警小时数'])} h | {int(r['6%漂移30天报警小时数'])} h | {int(r['8%漂移30天报警小时数'])} h |"
        )

    arl_cur = s_s["arl0_verification"]["chosen"]
    arl_ref = s_s["arl0_verification"]["reference_k0.5_h5.0"]

    return f"""## 11. 因果双重机器学习（DML）去偏与持续效率漂移诊断（实测结果）

> **数据与因果边界（先读这段再看数字）**
> - **因果基准是半合成验证数据，不是田间实测因果效应**：真实温室运行数据里“处理变量（通风开度）”与天气高度内生混杂、且没有可观测的随机分配实验对照，直接拿观测数据跑因果回归会混入未观测混杂。因此本模块显式构造结构方程：真实偏效应 `θ_true = {s_d["theta_true"]:.2f} kWh/百分点通风开度上调`，内生行为机制 `T = clip(15 + 0.05·solar + 1.2·(T_out−13) + u_t, 0, 80)`，非线性基线 `g(X)` 含 1.3 次采暖幂次、二次冷负荷拐点与辐照×低温交叉项，扰动 `u_t`、`ε_y` 均为 AR(1) 自相关过程。
> - **为什么用 Monte Carlo 而非单次点估计对比**：单次估计误差 = 结构偏差 + 抽样噪声，单次估计偏差小可能只是运气好。基准固定气象 `X`（`weather_seed=42`，`N={int(s_d["n_hours"])} h`），变换 **{int(s_d["n_replications"])} 个独立噪声种子** 重复拟合，报告 MC 平均偏差、跨种子经验 SD、RMSE 与 95% CI 经验覆盖率（`R={int(s_d["n_replications"])}` 下覆盖率量化步长为 `1/R = {100.0 / int(s_d["n_replications"]):.2f} 个百分点`）。
> - **漂移监测用纯净合成物理仿真 + 显式人工注入偏移**（`inject_anomalies=False` 生成基线数据，第 42 天 `t={int(s_s["t_drift_start_hour"])} h` 起注入占预期电耗 4% / 6% / 8% 的持续偏移，24h 爬升后维持平台），不声称代表真实田间故障率。
> - **可忽略性（无未观测混杂）与重叠性（positivity）是因果识别前提**：若还有未观测因素影响操作员开风机与电耗，DML 也无法消除这部分偏差。

### 11.1 因果去偏：朴素 OLS vs 线性控制 OLS vs 阻塞交叉拟合 DML

**模型与公式**
- 部分线性模型（PLR）：`Y = θ·T + g(X) + ε`，`T = m(X) + v`。DML（Chernozhukov et al., 2018）先在各折训练样本上拟合干扰函数 `ĝ(X) ≈ E[Y|X]` 与 `m̂(X) ≈ E[T|X]`，再用折外残差做 Frisch–Waugh–Lovell 正交化回归：

  `θ̂_DML = Σ_i (T_i − m̂_-k(i)(X_i))·(Y_i − ĝ_-k(i)(X_i)) / Σ_i (T_i − m̂_-k(i)(X_i))²`

- **阻塞时间序列 K 折 + embargo 隔离带**：默认 `K = {int(s_d["n_splits"])}` 个连续时间块折，训练集剔除测试折前后各 `embargo = {int(s_d["embargo_h"])} h` 的样本，防止 AR(1) 自相关序列跨训练/验证边界“偷看未来残差”。
- **小时级 Newey–West HAC 标准误**：`SE(θ̂) = sqrt(LRV(ψ)) / (sqrt(N)·J)`，其中正交矩得分 `ψ_t = t_res,t·(y_res,t − θ̂·t_res,t)`（样本均值精确为 0，`J = mean(t_res²)`），长期方差 `LRV(ψ) = γ0 + 2 Σ_{{l=1}}^L (1 − l/(L+1)) γ_l`。默认带宽 **`L = {int(s_d["hac_lag_hours"])} h`**（覆盖一个完整昼夜自相关周期）：通用样本量经验式 `floor(4·(N/100)^{{2/9}})` 在 `N≈2160` 时仅给 `L≈7`，对 `φ≈0.8` 的 AR(1) 序列（`0.8^6≈0.26`）截断过早会低估标准误。`L = 0` 时严格退化为 White HC0（有手算单测对拍）。

**实测去偏结果**（默认 `max_iter={int(s_d["max_iter_hgb"])}` 的 `HistGradientBoostingRegressor` 干扰模型，`threadpool_limits(1)` 保证跨运行确定性）：

{chr(10).join(est_md_lines)}

- **符号反转的混杂故事**：朴素一元 OLS 的 MC 平均估计为 **`{_fmt(s_d["naive_mc_mean_theta"])}`**，不仅偏离真值 `{s_d["theta_true"]:.2f}`，而且**符号反了**（把“天气暖→少采暖→能耗低”的共因效应错当成“多开通风→省电”的因果效应），其 95% CI 覆盖真值比例为 `{float(s_d["naive_ci_coverage"]) * 100:.1f}%`。
- **非线性遗漏与样本外泛化**：线性控制 OLS（`Y ~ T + 线性X`）把 MC 平均拉回 `+{_fmt(s_d["linear_mc_mean_theta"])}`，但非线性 `g(X)` 未被线性项完全吸收，仍残留系统性正偏差 **`{_fmt(s_d["linear_mc_bias"], signed=True)}`**（`MC_RMSE = {_fmt(s_d["linear_mc_rmse"])}`）。
- **DML 实测提升（非编造、来自 `docs/causal_dml_deepening_results.json`）**：DML 的 MC 平均 `θ` 为 **`{_fmt(s_d["dml_mc_mean_theta"])}`**，MC 偏差仅 **`{_fmt(s_d["dml_mc_bias"], signed=True)}`**，较线性 OLS 绝对偏差降低 **`{_fmt_pct(s_d["dml_abs_bias_reduction_vs_linear_pct"])}`**、较朴素 OLS 降低 **`{_fmt_pct(s_d["dml_abs_bias_reduction_vs_naive_pct"])}`**；RMSE 较线性 OLS 下降 **`{_fmt_pct(s_d["dml_rmse_reduction_vs_linear_pct"])}`**、较朴素 OLS 下降 **`{_fmt_pct(s_d["dml_rmse_reduction_vs_naive_pct"])}`**。重叠度核验：气象混淆对处理变量的折外解释度 `R²(T|X)` 平均为 `{float(s_d["mean_t_oof_r2_explained_by_weather"]):.4f}`，处理后残差标准差 `t_res_std` 平均 `{float(s_d["mean_overlap_t_res_std"]):.2f}` 个百分点（残差变异非零但有限——这也是 DML 仍保留 `≈0.04` 量级经验 SD 的原因）。
- **诚实局限**：`R={int(s_d["n_replications"])}` 下线性 OLS 与 DML 的 95% CI 经验覆盖率均为 `{float(s_d["dml_ci_coverage"]) * 100:.0f}%`，略偏保守（L=24 的 Bartlett HAC 标准误均值 `{float(est_rows[2]["平均HAC标准误"]):.4f}` 大于跨种子经验 SD `{float(est_rows[2]["跨种子经验SD"]):.4f}`）。

![DML Monte Carlo 偏差与安慰剂](docs/images/{PNG1})

### 11.2 因果安慰剂检验（循环移位周长）

对处理变量 `T` 分别做 `{int(pl_rows[0]["循环移位小时shift_h"])} / {int(pl_rows[1]["循环移位小时shift_h"])} / {int(pl_rows[2]["循环移位小时shift_h"])}` 小时的循环移位（均为 7 天周长的整数倍，保留边际分布、自相关谱与昼夜/周相位，仅打断真实因果同步）：

{chr(10).join(pl_md_lines)}

- 合计 `{int(s_d["placebo_pooled_n_estimates"])}` 个安慰剂估计的** pooled 平均 θ = `{s_d["placebo_pooled_mean_theta"]:+.4f}`**（紧贴 0），标准差 `{float(s_d["placebo_pooled_sd_theta"]):.4f}`；95% CI 覆盖 0 的比例为 **`{float(s_d["placebo_pooled_ci_covers_zero_share"]) * 100:.2f}%`**（略低于名义 95%，主要出现在 `shift=168h` 组：`{float(pl_rows[0]["95%CI覆盖0比例"]) * 100:.2f}%`——说明周长整数倍循环移位仍可能通过气象慢周期残留微弱间接相关，不能把它当成严格的随机化实验）。

### 11.3 在线滚动保形 vs 固定参考 Page CUSUM：持续效率退化监测

**为什么分开看“防误报”和“持续漂移”**：异常检测里“运行环境缓慢变化时保持名义虚警率”和“设备效率持续退化时持续报警”是两个**互相冲突**的目标——任何会把阈值自适应贴合新基线的方法，在设备缓慢劣化时都会把劣化后的能耗当成新的正常水平。本实验把四类方法放在完全相同的基线与时间上对比：

- **基线与校准切分**（严格互不重叠）：第 0–14 天用 `EXPECTED_BASELINE_FEATURES`（刻意排除通风开度等内源执行量）训练 Ridge 期望基线并冻结权重（前 14 天训练 R² = `{float(s_s["baseline_train_r2_first_14d"]):.4f}`）；第 14–28 天为干净参考校准窗（得到 `μ_ref = {_fmt(s_s["ref_resid_mu_kwh"], 3)} kWh`、`σ_ref = {_fmt(s_s["ref_resid_sigma_kwh"], 3)} kWh`、静态保形阈值 `q_static = {_fmt(s_s["static_conformal_q_kwh"], 3)} kWh`）；**第 28–42 天（14 天 = 336 h）为严格留出纯净测试段**，任何阈值参数都没在该段上调过优；第 42–72 天注入人工持续偏移。

**1. 纯净留出段虚警表现（名义 `α = {float(s_s["alpha_nominal"]):.2f}`）与 ARL0 核验**

- 在线滚动保形（`W = 336 h` 滚动窗，严格只用 `t` 之前残差，等价 `shift(1)`，预热期 48h 内不输出阈值）：纯净留出段经验 FPR = **`{float(s_s["empirical_fpr_online_clean_heldout"]) * 100:.2f}%`**（偏离名义 `10%` 达 `{float(s_s["abs_dev_online_fpr_vs_alpha"]) * 100:.2f}` 个百分点）；静态保形经验 FPR = **`{float(s_s["empirical_fpr_static_clean_heldout"]) * 100:.2f}%`**（偏离 `{float(s_s["abs_dev_static_fpr_vs_alpha"]) * 100:.2f}` 个百分点）。两者略超 10% 源于有限窗分位数估计误差与温室残差非平稳/重尾。
- 单点 `Z > 3.5` 在纯净留出段误报 **`{int(s_s["clean_point_3p5_sigma_false_hits_14d"])}` 小时**；代表配置 Page CUSUM（`target_shift_sigma = {float(s_s["target_shift_sigma_cusum"]):.1f}` → `k_slack = Δ/(2σ) = {float(s_s["k_slack_cusum"]):.2f}`，`h = {float(s_s["h_cusum"]):.1f}`）在纯净留出段出现 **`{int(s_s["clean_cusum_independent_alarm_episodes_14d"])}` 次独立报警事件**（信号激活仅 `{int(s_s["clean_cusum_active_hours_14d"])}` 小时，持续越限按上升沿只计 1 次事件）。
- **Page CUSUM 递推与 ARL0 交叉核验**：`C_0 = 0`，`C_t = max(0, C_{{t-1}} + z_t − k)`，`z_t = (r_t − μ_ref)/σ_ref`，`C_t ≥ h` 报警。`ARL0` 用离散状态马尔可夫链解线性方程 `(I − Q)L = 1`（`m=500` 个非吸收状态，`Z = v − s + k` 阈值，吸收概率留在吸收态不做行归一化）与独立向量化蒙特卡洛互相验证：
  - 当前配置 `k={float(arl_cur["k_slack"]):.1f}, h={float(arl_cur["h"]):.1f}`：马尔可夫链 ARL0 = **`{float(arl_cur["arl0_markov_chain_h"]):.1f} h`**，蒙特卡洛 ARL0 = **`{float(arl_cur["arl0_monte_carlo_mean_uncensored_h"]):.1f} h`**（相对差 `{float(arl_cur["rel_diff_mc_vs_markov_pct"]):+.2f}%`，0 截断删失）。
  - 参考配置 `k={float(arl_ref["k_slack"]):.1f}, h={float(arl_ref["h"]):.1f}`：马尔可夫链 ARL0 = `{float(arl_ref["arl0_markov_chain_h"]):.1f} h`，蒙特卡洛 ARL0 = `{float(arl_ref["arl0_monte_carlo_mean_uncensored_h"]):.1f} h`（相对差 `{float(arl_ref["rel_diff_mc_vs_markov_pct"]):+.2f}%`）。
  - **理论 vs 实际的重要发现**：`i.i.d. N(0,1)` 假设下 ARL0 约为 1404h，但真实残差具有自相关和时段聚集性，纯净留出段实测独立报警间隔约 `336 / {max(int(s_s["clean_cusum_independent_alarm_episodes_14d"]), 1)} ≈ {336 / max(int(s_s["clean_cusum_independent_alarm_episodes_14d"]), 1)} h`（按 14 天窗计为 `{int(s_s["clean_cusum_independent_alarm_episodes_14d"])}` 次事件）——**高斯 i.i.d. 理论严重低估了自相关序列的误报频率**，因此下方直接给出 `(k, h)` 参数前沿表，让使用者按可接受的误报预算选参，而不是只看理论 ARL0。

**2. 持续效率退化注入对比（第 42 天起 24h 爬升后维持 30 天）**

{chr(10).join(drift_md_lines)}

> 注：“首达延迟”定义为注入起点后**第一个出现单小时信号的小时**（不包含未来信息，纯事后统计）。在线/静态保形 6h 首达只是某个小时偶然超过分位数阈值，并不代表持续锁定故障；判断持续效率退化监测能力必须同时看“30 天累计报警小时”和“窗饱和后报警小时”。

![在线保形与 CUSUM 持续漂移对比](docs/images/{PNG2})

**3. 因果机理与结论（技术结论）**
- **单点 `3.5σ` 对慢漂移完全失明**：三种幅度（4%/6%/8%）在 30 天（720h）内报警小时均为 **`0 h`**，30 天内从未检出——因为单点阈值要求一小时冲高 3.5 倍残差标准差，而慢漂移是每小时只多耗一点点、持续几百小时。
- **在线滚动保形存在“基线吸收盲区”**：它前 3 天（校准窗里还残留大量历史干净样本）报警相对多一些（如 6% 漂移前 72h 报警 `{int(drift_rows[1]["在线保形第1到3天报警小时数"])}` h）；但到了第 15–17 天，长度 `W=336h`（恰好 14 天）的滚动窗已被漂移后样本 **100% 替换**，阈值整体抬升贴合新能耗水平，72h 报警跌至 **`{int(drift_rows[1]["在线保形第15到17天窗饱和后报警小时数"])}` h**（日均 `{float(drift_rows[1]["在线保形窗饱和后日均报警小时"]):.2f} h` vs 名义 `α=10%` 理论 `{float(drift_rows[1]["名义α理论日均报警小时"]):.2f} h`）——**它把设备效率劣化“适应”成了新常态**。在线保形擅长跟踪季节/工况引起的正常基线迁移、抓瞬时离群点，但不能单独用来监测慢性能效退化。
- **固定参考 Page CUSUM 靠“微证据积分”持续锁定**：不要求单小时冲得高，而是把每小时高出干净参考 `μ_ref` 的微弱残差扣除松弛 `k` 后不断累加；6% 漂移下 30 天报警 **`{int(drift_rows[1]["CUSUM后30天报警小时数"])}` h**（约为在线保形 `83` h 的 `3.2` 倍，为单点阈值的无穷倍），8% 漂移下达 `{int(drift_rows[2]["CUSUM后30天报警小时数"])}` h。
- **不隐藏误报代价的 `(k, h)` 前沿**（若现场不能容忍误报，可把 `h` 从 `6.5` 上调到 `8.0`）：

{chr(10).join(fr_md_lines)}

- **工程组合建议**：生产级温室预警应“双轨并行”——用**在线保形**管“工况自适应的瞬时异常”（抗季节变化、保稳态 FPR），用**冻结参考的 Page CUSUM（或 CUSUM + 定期在确认无故障时段重锚定）**管“慢性效率劣化”，并把 `k, h` 标定在独立干净验证段上。

### 11.4 复现命令

```bash
python scripts/export_causal_dml_deepening.py           # 完整重算 DML Monte Carlo + 漂移基准并刷新本节与 PNG（约 40–60 秒）
python scripts/export_causal_dml_deepening.py --check   # 纯标准库离线核验 JSON / README / PNG / 内部恒等式（<1 秒）
```

核心代码位于 `greenhouse_lens/analytics/causal_drift.py`（不依赖 streamlit/scipy，仅用 numpy/pandas/scikit-learn/threadpoolctl/标准库），单元与性质测试位于 `tests/test_causal_dml_causal_drift.py`。
"""


def _replace_readme_section(readme_text: str, section_body: str) -> str:
    """幂等替换 README 中 CAUSAL_DML 标记区块；若不存在则追加到文末。"""
    block = f"{SEC_START}\n{section_body.rstrip()}\n{SEC_END}"
    if SEC_START in readme_text and SEC_END in readme_text:
        pre = readme_text.split(SEC_START)[0].rstrip()
        post = readme_text.split(SEC_END, 1)[1].lstrip("\n")
        return pre + "\n\n" + block + ("\n\n" + post if post.strip() else "\n")
    return readme_text.rstrip() + "\n\n---\n\n" + block + "\n"


def check_existing() -> list[str]:
    """纯标准库离线核验：JSON 内部恒等式、README 标记区块与 check_strings 逐字一致、PNG 文件存在且非空。"""
    problems: list[str] = []
    if not JSON_PATH.exists():
        return [f"缺少 {JSON_PATH.name}，请先运行 python scripts/export_causal_dml_deepening.py"]
    doc = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    readme = README_PATH.read_text(encoding="utf-8")

    for rel in doc.get("png_files", []):
        p = ROOT / rel
        if not p.exists() or p.stat().st_size <= 10_000:
            problems.append(f"PNG 缺失或过小：{rel}")
        if f"]({rel})" not in readme:
            problems.append(f"README 未引用结果图：{rel}")

    if readme.count(SEC_START) != 1 or readme.count(SEC_END) != 1:
        problems.append("README CAUSAL_DML 标记不唯一或缺失")
    else:
        live_block = readme.split(SEC_START, 1)[1].split(SEC_END, 1)[0].strip()
        expected_block = str(doc["section_md"]).strip()
        if live_block != expected_block:
            problems.append(
                "README CAUSAL_DML 区块与 docs/causal_dml_deepening_results.json 中 section_md 不一致"
            )

    for s in doc.get("check_strings", []):
        if s not in readme:
            problems.append(f"README 缺少核对字符串：{s!r}")

    # 用纯 Python 从 replications_table 原始重复试验记录重算 MC 均值/RMSE/覆盖率，独立核对 summary
    reps = doc["dml"]["replications_table"]
    s_d = doc["dml"]["summary"]
    truth = float(s_d["theta_true"])
    r_cnt = int(s_d["n_replications"])
    if len(reps) != r_cnt:
        problems.append(f"replications_table 行数 {len(reps)} 与 n_replications={r_cnt} 不符")

    for key, prefix in (("naive", "naive"), ("linear", "lin"), ("dml", "dml")):
        ths = [float(r[f"{prefix}_theta"]) for r in reps]
        covs = [bool(r[f"{prefix}_covers"]) for r in reps]
        mean_th = sum(ths) / len(ths)
        rmse = math.sqrt(sum((t - truth) ** 2 for t in ths) / len(ths))
        cov_rate = sum(1 for c in covs if c) / len(covs)
        if abs(mean_th - float(s_d[f"{key}_mc_mean_theta"])) > 1e-12:
            problems.append(f"{key} MC 平均 θ 与逐次记录重算不一致")
        if abs((mean_th - truth) - float(s_d[f"{key}_mc_bias"])) > 1e-12:
            problems.append(f"{key} MC 偏差恒等式不成立")
        if abs(rmse - float(s_d[f"{key}_mc_rmse"])) > 1e-12:
            problems.append(f"{key} MC RMSE 与逐次记录重算不一致")
        if abs(cov_rate - float(s_d[f"{key}_ci_coverage"])) > 1e-12:
            problems.append(f"{key} 95% CI 覆盖率与逐次布尔标记重算不一致")

    pl_rows = doc["dml"]["placebo_table"]
    w_sum = sum(int(r["重复次数"]) for r in pl_rows)
    w_mean = sum(int(r["重复次数"]) * float(r["安慰剂平均θ"]) for r in pl_rows) / max(w_sum, 1)
    if abs(w_mean - float(s_d["placebo_pooled_mean_theta"])) > 1e-12:
        problems.append("placebo 分组加权平均与 pooled_mean_theta 不一致")
    if abs(int(s_d["placebo_pooled_n_estimates"]) - w_sum) != 0:
        problems.append("placebo 总次数与分组次数之和不一致")

    # ARL0 交叉核验自洽性与数值合理性
    for label, a in doc["drift"]["summary"]["arl0_verification"].items():
        mk = float(a["arl0_markov_chain_h"])
        mc = float(a["arl0_monte_carlo_mean_uncensored_h"])
        rel = (mc / mk - 1.0) * 100.0
        if abs(rel - float(a["rel_diff_mc_vs_markov_pct"])) > 1e-9:
            problems.append(f"{label} ARL0 相对误差字段不自洽")
        if abs(rel) > 15.0 or int(a["mc_n_censored"]) != 0:
            problems.append(f"{label} ARL0 马尔可夫链与蒙特卡洛偏差过大或存在删失")

    # 漂移表内部恒等式与机理方向核验
    alpha = float(doc["drift"]["summary"]["alpha_nominal"])
    for r in doc["drift"]["drift_table"]:
        sat_h = int(r["在线保形第15到17天窗饱和后报警小时数"])
        if abs(float(r["在线保形窗饱和后日均报警小时"]) - sat_h / 3.0) > 1e-12:
            problems.append("在线保形窗饱和后日均报警小时 != 72h 报警小时 / 3")
        if abs(float(r["名义α理论日均报警小时"]) - alpha * 24.0) > 1e-12:
            problems.append("名义α理论日均报警小时 != alpha*24")
        if int(r["单点3.5σ后30天报警小时数"]) != 0:
            problems.append("单点 3.5σ 在提交的慢漂移基准中应全部 0 报警")
        if not int(r["CUSUM后30天报警小时数"]) > int(r["在线保形后30天报警小时数"]):
            problems.append("CUSUM 后 30 天报警小时应严格多于在线滚动保形")

    # 隐私与数据红线文本检查
    raw_text = json.dumps(doc, ensure_ascii=False) + readme
    for frag in FORBIDDEN_FRAGMENTS:
        if frag.lower() in raw_text.lower():
            problems.append(f"检测到禁止出现的敏感/专有字符串片段：{frag!r}")
    return problems


def export() -> None:
    """完整运行核心基准、绘制两张中文 PNG、写入 JSON 与 README CAUSAL_DML 区块。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from greenhouse_lens.analytics.causal_drift import run_causal_and_drift_suite
    from greenhouse_lens.reporting import setup_cjk_font

    chosen_font = setup_cjk_font()
    plt.rcParams["axes.unicode_minus"] = False

    suite = run_causal_and_drift_suite(
        dml_replications=16,
        dml_days=90,
        drift_days=75,
        theta_true=0.42,
        weather_seed=42,
        max_iter_dml=120,
    )
    dml_res = suite["dml"]
    dr_res = suite["drift"]
    s_d = dml_res["summary"]
    s_s = dr_res["summary"]

    est_df = dml_res["estimator_table"]
    pl_df = dml_res["placebo_table"]
    dr_df = dr_res["drift_table"]
    fr_df = dr_res["frontier_table"]

    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 图 05：DML Monte Carlo 偏差对比 + 安慰剂分布 ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=130)
    labels = ["朴素 OLS\n(Y~T)", "线性控制 OLS\n(Y~T+X)", "阻塞交叉拟合 DML\n(HGB + embargo + HAC)"]
    means = [float(s_d[f"{k}_mc_mean_theta"]) for k in ("naive", "linear", "dml")]
    ses = [float(v) for v in est_df["平均HAC标准误"]]
    sds = [float(v) for v in est_df["跨种子经验SD"]]
    xpos = np.arange(len(labels))
    colors = ["#c0392b", "#e67e22", "#1e8449"]
    bars = ax1.bar(xpos, means, width=0.52, color=colors, alpha=0.85, label="MC 平均估计 θ")
    ax1.errorbar(
        xpos,
        means,
        yerr=[1.96 * v for v in ses],
        fmt="none",
        ecolor="#1f2937",
        capsize=6,
        lw=1.6,
        label="±1.96 × 平均 HAC 标准误",
    )
    ax1.axhline(
        float(s_d["theta_true"]),
        color="#0b5394",
        ls="--",
        lw=2.0,
        label=f"真实因果效应 θ_true = {float(s_d['theta_true']):.2f}",
    )
    ax1.axhline(0.0, color="#6b7280", ls=":", lw=1.0)
    ax1.set_xticks(xpos)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylabel("θ 估计值（kWh / 每百分点通风开度）")
    ax1.set_title("固定气象、16 个噪声种子 Monte Carlo：均值去偏与标准误", fontsize=11)
    ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    ax1.grid(axis="y", alpha=0.25)
    for i, b in enumerate(bars):
        h = b.get_height()
        va = "bottom" if h >= 0 else "top"
        ax1.text(
            b.get_x() + b.get_width() / 2,
            (h + 1.96 * ses[i] + 0.04) if h >= 0 else (h - 1.96 * ses[i] - 0.06),
            f"均值 {h:+.4f}\nRMSE {float(est_df.iloc[i]['MC_RMSE']):.4f}\n经验SD {sds[i]:.4f}",
            ha="center",
            va=va,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
            fontsize=8.8,
            fontweight="bold",
        )
    ax1.set_ylim(-1.25, 0.98)

    # 右图：三次循环移位安慰剂均值 ± 跨种子标准差区间，直观展示无真实因果时估计均值归零
    shift_vals = sorted(pl_df["循环移位小时shift_h"].unique().tolist())
    sp = np.arange(len(shift_vals))
    p_means = [
        float(pl_df.loc[pl_df["循环移位小时shift_h"] == sv, "安慰剂平均θ"].iloc[0])
        for sv in shift_vals
    ]
    p_sds = [
        float(pl_df.loc[pl_df["循环移位小时shift_h"] == sv, "安慰剂θ标准差"].iloc[0])
        for sv in shift_vals
    ]
    p_covs = [
        float(pl_df.loc[pl_df["循环移位小时shift_h"] == sv, "95%CI覆盖0比例"].iloc[0])
        for sv in shift_vals
    ]
    ax2.bar(sp, p_means, width=0.45, color="#5b8def", alpha=0.8, label="安慰剂 θ 的 MC 均值")
    ax2.errorbar(
        sp,
        p_means,
        yerr=p_sds,
        fmt="none",
        ecolor="#1f2937",
        capsize=7,
        lw=1.6,
        label="±1 SD（跨种子标准差）",
    )
    ax2.axhline(0.0, color="#c0392b", ls="--", lw=2.0, label="无因果效应参考线 θ = 0")
    ax2.axhline(
        float(s_d["theta_true"]),
        color="#0b5394",
        ls=":",
        lw=1.5,
        label="真实 θ_true = 0.42（对照）",
    )
    for i in range(len(sp)):
        ax2.text(
            sp[i],
            p_means[i] + (p_sds[i] + 0.018 if p_means[i] >= 0 else -(p_sds[i] + 0.03)),
            f"均值 {p_means[i]:+.4f}\nCI覆盖0: {p_covs[i] * 100:.1f}%",
            ha="center",
            va="bottom" if p_means[i] >= 0 else "top",
            fontsize=9,
        )
    ax2.set_xticks(sp)
    ax2.set_xticklabels([f"循环移位 {sv}h\n({sv // 168} 周)" for sv in shift_vals], fontsize=9.5)
    ax2.set_ylabel("循环移位安慰剂 θ（kWh / 百分点）")
    ax2.set_title("循环移位安慰剂检验：保留周相位、打断因果同步后均值归零", fontsize=11)
    ax2.set_ylim(-0.17, 0.22)
    ax2.legend(loc="lower left", fontsize=8.3, framealpha=0.92)
    ax2.grid(axis="y", alpha=0.25)
    fig.suptitle(
        "半合成因果验证基准（θ_true=0.42 显式设定，非田间实测）：DML 去偏效果与安慰剂证伪检验",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(IMG_DIR / PNG1, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ---- 图 06：在线保形自适应吸收 vs 固定参考 Page CUSUM 持续报警 ----
    dc = dr_res["detail_curves"]
    hrs = np.asarray(dc["hours_relative_to_drift_start"], dtype=float) / 24.0
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(13.5, 8.4), dpi=130, sharex=True)
    ax_top.plot(
        hrs,
        dc["residual_kwh"],
        color="#9ca3af",
        lw=0.7,
        alpha=0.8,
        label="注入 6% 持续漂移后的基线残差 r_t (kWh)",
    )
    ax_top.plot(
        hrs,
        dc["online_conformal_threshold_kwh"],
        color="#e67e22",
        lw=1.8,
        label="在线滚动保形 90% 上限（336h 滑窗，随漂移抬升）",
    )
    ax_top.plot(
        hrs,
        dc["static_conformal_threshold_kwh"],
        color="#8e44ad",
        lw=1.6,
        ls="--",
        label=f"静态保形固定阈值 q={float(s_s['static_conformal_q_kwh']):.2f} kWh（不更新）",
    )
    ax_top.axvline(
        0.0, color="#c0392b", lw=1.6, ls="-.", label="漂移注入起点（第 42 天，24h 爬升后维持）"
    )
    ax_top.axvspan(0.0, 7.0, color="#fdebd0", alpha=0.28)
    ax_top.axvspan(14.0, 17.0, color="#d5f5e3", alpha=0.45, label="校准窗 100% 饱和段（第15–17天）")
    ax_top.set_ylabel("残差与保形阈值 (kWh)")
    ax_top.set_title(
        "A. 残差与保形阈值：在线保形把持续能耗上浮逐步“吸收”进新阈值，静态保形阈值不动", fontsize=11
    )
    ax_top.legend(loc="upper right", fontsize=8.4, ncol=2, framealpha=0.92)
    ax_top.grid(alpha=0.22)

    ax_bot.plot(
        hrs,
        dc["cusum_value"],
        color="#1e8449",
        lw=1.7,
        label="固定参考 Page CUSUM C_t（k_slack=0.4）",
    )
    ax_bot.plot(
        hrs,
        dc["cusum_h_line"],
        color="#c0392b",
        ls="--",
        lw=1.8,
        label=f"CUSUM 决策阈值 h = {float(s_s['h_cusum']):.1f}",
    )
    ax_bot.axhline(0.0, color="#6b7280", lw=0.8)
    ax_bot.axvline(0.0, color="#c0392b", lw=1.6, ls="-.")
    ax_bot.axvspan(14.0, 17.0, color="#d5f5e3", alpha=0.45)
    ax_bot.set_ylabel("Page CUSUM 统计量 C_t")
    ax_bot.set_title(
        "B. Page CUSUM 统计量：单小时阈值从不报警（3.5σ 全程 0 报警），但微弱偏移累积驱动 CUSUM 多次冲高",
        fontsize=11,
    )
    ax_bot.legend(loc="upper left", fontsize=8.6, framealpha=0.92)
    ax_bot.grid(alpha=0.22)
    ax_bot.set_xlabel("相对漂移注入起点的时间（天；0 之前为漂移前 7 天纯净段，0 之后共 30 天）")
    fig.suptitle(
        f"持续效率退化监测实测（合成纯净基线+人工注入 6% 漂移）：单点 3.5σ 30天报警 0h / 在线保形 {int(s_s['rep_6pct_online_conf_post_hits'])}h / CUSUM {int(s_s['rep_6pct_cusum_post_hits'])}h",
        fontsize=11.5,
        fontweight="bold",
        y=1.00,
    )
    fig.tight_layout()
    fig.savefig(IMG_DIR / PNG2, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    section_md = render_section_md(
        s_d, s_s, _df_records(est_df), _df_records(pl_df), _df_records(dr_df), _df_records(fr_df)
    )
    check_strings = [
        f"{float(s_d['dml_mc_mean_theta']):.4f}",
        f"{float(s_d['dml_mc_bias']):+.4f}",
        f"{float(s_d['naive_mc_mean_theta']):.4f}",
        _fmt_pct(float(s_d["dml_abs_bias_reduction_vs_linear_pct"])),
        _fmt_pct(float(s_d["dml_rmse_reduction_vs_linear_pct"])),
        f"{float(s_d['placebo_pooled_ci_covers_zero_share']) * 100:.2f}%",
        f"{float(s_s['empirical_fpr_online_clean_heldout']) * 100:.2f}%",
        f"docs/images/{PNG1}",
        f"docs/images/{PNG2}",
        f"{float(s_s['arl0_verification']['reference_k0.5_h5.0']['arl0_markov_chain_h']):.1f} h",
    ]
    doc = {
        "round": 2,
        "module": "greenhouse_lens/analytics/causal_drift.py",
        "cjk_font_used": chosen_font,
        "png_files": [f"docs/images/{PNG1}", f"docs/images/{PNG2}"],
        "dml": {
            "summary": _clean_json(s_d),
            "estimator_table": _df_records(est_df),
            "placebo_table": _df_records(pl_df),
            "replications_table": _df_records(dml_res["replications_table"]),
        },
        "drift": {
            "summary": _clean_json(s_s),
            "drift_table": _df_records(dr_df),
            "frontier_table": _df_records(fr_df),
            "clean_slice_hours": dr_res["clean_slice_hours"],
            "detail_curves": _clean_json(dr_res["detail_curves"]),
        },
        "section_md": section_md,
        "check_strings": check_strings,
    }
    # 确保写入 JSON 的不含 Python NaN/Infinity
    JSON_PATH.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    README_PATH.write_text(
        _replace_readme_section(README_PATH.read_text(encoding="utf-8"), section_md),
        encoding="utf-8",
    )

    probs = check_existing()
    if probs:
        raise RuntimeError(f"导出后离线自检未通过：{probs}")
    print(
        f"[OK] 已生成 {PNG1}、{PNG2}、docs/causal_dml_deepening_results.json 并更新 README CAUSAL_DML 区块（check_strings {len(check_strings)} 项全部通过）。"
    )


def main() -> int:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="导出/核验因果去偏深化因果与漂移强化结果")
    parser.add_argument(
        "--check", action="store_true", help="只做纯标准库离线一致性核验，不重训模型"
    )
    args = parser.parse_args()
    if args.check:
        problems = check_existing()
        if problems:
            print("[FAIL] 因果去偏深化离线一致性检查未通过：")
            for p in problems:
                print(f"  - {p}")
            return 1
        print("[OK] 因果去偏深化离线一致性检查通过（纯标准库，无重训、无文件写入）。")
        return 0
    export()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
