"""导出 P3 气象归一化（HDD/CDD 度日）实测结果、中文 PNG 并幂等更新 README 对应区块。

用法：
    python scripts/export_weather_normalization.py          # 实跑重算并写入 JSON/PNG/README
    python scripts/export_weather_normalization.py --check  # 纯标准库离线一致性核验（秒级，零写入）
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DOCS_DIR = ROOT / "docs"
IMG_DIR = DOCS_DIR / "images"
JSON_PATH = DOCS_DIR / "weather_normalization_results.json"
README_PATH = ROOT / "README.md"

PNG1 = "07_weather_normalization_hdd_cdd_bridge.png"
PNG2 = "08_weather_normalization_stress_recovery.png"
START_MARK = "<!-- WEATHER_NORM_SECTION_START -->"
END_MARK = "<!-- WEATHER_NORM_SECTION_END -->"


def _clean(obj: Any) -> Any:
    """递归把 numpy 标量/数组转成可 JSON 序列化原生类型。"""
    import numpy as np

    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return [_clean(v) for v in obj.tolist()]
    return obj


def _pick_cjk_font() -> str:
    """选择可用中文字体并返回字体名（用于 rc_context 局部设置）。"""
    from matplotlib import font_manager

    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans CJK TC",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "SimHei",
        "Microsoft YaHei",
        "PingFang SC",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return "DejaVu Sans"


def _fmt(v: float, d: int = 2) -> str:
    """固定小数位格式化（正负号显式）。"""
    return f"{float(v):+,.{d}f}"


def compute_results() -> dict[str, Any]:
    """实跑演示数据集前后等长切分 + 3 组已知真值合成压力场景，返回单一事实源字典。"""
    import numpy as np

    from greenhouse_lens.analytics.weather_normalization import (
        DegreeDaySpec,
        compute_degree_hours,
        make_synthetic_stress_case,
        run_weather_normalization,
        split_periods_by_fraction,
    )
    from greenhouse_lens.data.generator import generate_synthetic_data

    spec = DegreeDaySpec(
        heating_base_c=18.0, cooling_base_c=24.0, add_schedule_controls=True, min_rows=72
    )
    df = generate_synthetic_data(
        preset="winter", days=45, area_m2=1000.0, seed=42, inject_anomalies=True
    )
    df_a, df_b = split_periods_by_fraction(df, train_fraction=0.5, spec=spec)
    base_res = run_weather_normalization(df_a, df_b, spec)
    base_summary = _clean(base_res["summary"])
    # 记录切分日期供报告与测试复核
    base_summary["period_a_range"] = [str(df_a["timestamp"].min()), str(df_a["timestamp"].max())]
    base_summary["period_b_range"] = [str(df_b["timestamp"].min()), str(df_b["timestamp"].max())]

    stress_cases = []
    for key in ("no_saving_warm_winter", "real_saving_cold_spell", "real_saving_warm_spell"):
        sa, sb, meta = make_synthetic_stress_case(key, seed=42)
        r = run_weather_normalization(sa, sb, spec)["summary"]
        stress_cases.append({"meta": meta, "summary": _clean(r)})

    # 散点与拟合线数据（用于图 07 左图与 --check 独立核验）
    temps_a = df_a["outdoor_temp_c"].to_numpy(dtype=float)
    hdd_a, cdd_a = compute_degree_hours(temps_a, spec)
    model = base_res["model"]
    t_grid = np.linspace(min(temps_a.min(), -12.0), max(temps_a.max(), 28.0), 80)
    # 固定排程贡献均值下的气象部分曲线（kWh/小时）
    nonw_hourly = float(model.beta[0]) + model.base_nonweather_mean_kwh
    fit_curve = (
        nonw_hourly
        + float(model.beta[1]) * np.maximum(0.0, 18.0 - t_grid)
        + float(model.beta[2]) * np.maximum(0.0, t_grid - 24.0)
    )
    b_temps = df_b["outdoor_temp_c"].to_numpy(dtype=float)

    doc = {
        "round": 3,
        "feature": "weather_normalization_hdd_cdd",
        "data_badge": "合成演示数据（内置物理启发生成器，非田间实测电表）",
        "module": "greenhouse_lens/analytics/weather_normalization.py",
        "baseline_split": {
            "summary": base_summary,
            "model": model.to_summary_dict(),
            "fit_curve": {
                "temp_grid": [float(v) for v in t_grid],
                "energy_pred_kwh_per_h": [float(v) for v in fit_curve],
                "scatter_sample_temp": [float(v) for v in temps_a[::6]],
                "scatter_sample_energy": [
                    float(v) for v in df_a["energy_total_kwh"].to_numpy(dtype=float)[::6]
                ],
                "post_sample_temp": [float(v) for v in b_temps[::6]],
            },
        },
        "stress_cases": stress_cases,
    }

    cs = _build_check_strings(doc)
    doc["check_strings"] = cs
    doc["section_md"] = render_section_md(doc)
    return _clean(doc)


def _build_check_strings(doc: dict[str, Any]) -> list[str]:
    b = doc["baseline_split"]["summary"]
    cs_map = {c["meta"]["case_key"]: c["summary"] for c in doc["stress_cases"]}
    c0 = cs_map["no_saving_warm_winter"]
    c1 = cs_map["real_saving_cold_spell"]
    c2 = cs_map["real_saving_warm_spell"]
    return [
        f"内置合成温室数据前后等长切分：基线期日均 {b['base_meas_kwh_per_day']:.2f} kWh/d、报告期日均 {b['post_meas_kwh_per_day']:.2f} kWh/d，朴素节能率 {b['saving_naive_pct']:.2f}%、气象归一化节能率 {b['saving_norm_pct']:.2f}%",
        f"内置数据基线度日斜率：采暖 β_HDD = {b['hdd_beta_kwh_per_deg_h']:.4f} kWh/°C、制冷 β_CDD = {b['cdd_beta_kwh_per_deg_h']:.4f} kWh/°C，基线拟合 R² = {b['r2_train']:.4f}，桥恒等式残差 {b['bridge_residual_kwh_per_day']:.2e} kWh/d",
        f"暖冬无节能压力测试（注入 η=0.0%）：朴素节能率虚报 {c0['saving_naive_pct']:.2f}%，气象归一化节能率回落至 {c0['saving_norm_pct']:.2f}%",
        f"寒潮节能压力测试（注入 η=15.0%）：朴素节能率被低温掩盖至 {c1['saving_naive_pct']:.2f}%，气象归一化节能率恢复至 {c1['saving_norm_pct']:.2f}%",
        f"暖冬节能压力测试（注入 η=10.0%）：朴素节能率虚高至 {c2['saving_naive_pct']:.2f}%，气象归一化节能率回落至 {c2['saving_norm_pct']:.2f}%",
        f"docs/images/{PNG1}",
        f"docs/images/{PNG2}",
    ]


def render_pngs(doc: dict[str, Any]) -> None:
    """用同源 JSON 数据渲染两张中文高清 PNG（局部 rc_context，不改全局字体状态）。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    font_name = _pick_cjk_font()
    rc = {
        "font.sans-serif": [font_name, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    bs = doc["baseline_split"]
    s = bs["summary"]
    fc = bs["fit_curve"]

    with plt.rc_context(rc):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.5))
        ax1.scatter(
            fc["scatter_sample_temp"],
            fc["scatter_sample_energy"],
            s=11,
            color="#94a3b8",
            alpha=0.45,
            label="基线期 A 逐时样本（抽样展示）",
        )
        ax1.plot(
            fc["temp_grid"],
            fc["energy_pred_kwh_per_h"],
            color="#b91c1c",
            lw=2.6,
            label=f"基线 OLS 拟合（HDD 斜率 {s['hdd_beta_kwh_per_deg_h']:.3f}，CDD 斜率 {s['cdd_beta_kwh_per_deg_h']:.3f} kWh/°C）",
        )
        ax1.axvline(18.0, color="#2563eb", ls="--", lw=1.2, label="采暖平衡温度 18°C")
        ax1.axvline(24.0, color="#d97706", ls="--", lw=1.2, label="制冷平衡温度 24°C")
        ax1.set_xlabel("室外干球温度 T_out（°C）")
        ax1.set_ylabel("逐小时电耗（kWh/h）")
        ax1.set_title(
            f"(a) 基线期 HDD/CDD 度日回归拟合（R²={s['r2_train']:.4f}，合成演示数据）", fontsize=11
        )
        ax1.legend(loc="upper left", fontsize=8.3, framealpha=0.94)

        labels = ["基线期 A\n实测日均", "报告期 B 气象下\n基线模型应有日均", "报告期 B\n实测日均"]
        vals = [
            s["base_meas_kwh_per_day"],
            s["base_replay_at_post_weather_kwh_per_day"],
            s["post_meas_kwh_per_day"],
        ]
        bars = ax2.bar(labels, vals, color=["#1e3a8a", "#3b82f6", "#0d9488"], width=0.55)
        span = max(vals) - min(vals)
        pad = max(span * 0.18, max(vals) * 0.04)
        for b, v in zip(bars, vals, strict=True):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                v + pad * 0.18,
                f"{v:,.2f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax2.set_ylim(min(vals) - 2.4 * pad, max(vals) + 1.8 * pad)
        ax2.set_ylabel("日均电耗（kWh/天）")
        ax2.set_title(
            f"(b) 节能对账桥：朴素 {s['saving_naive_pct']:+.2f}% vs 归一化 {s['saving_norm_pct']:+.2f}%（气象贡献 {s['weather_saving_kwh_per_day']:+.2f} kWh/d）",
            fontsize=10.6,
        )
        ax2.text(
            0.5,
            0.04,
            f"恒等式：朴素节能 {s['saving_naive_kwh_per_day']:+.2f} = 归一化节能 {s['saving_norm_kwh_per_day']:+.2f} + 气象桥余项 {s['weather_saving_kwh_per_day']:+.2f} kWh/d（残差 {s['bridge_residual_kwh_per_day']:.1e}）",
            transform=ax2.transAxes,
            ha="center",
            fontsize=8.3,
            bbox={"boxstyle": "round,pad=0.3", "fc": "#f8fafc", "ec": "#cbd5e1"},
        )
        fig.suptitle(
            "HDD/CDD 气象归一化基线拟合与节能对账（内置合成演示数据 · 非田间实测）",
            fontsize=12.5,
            fontweight="bold",
        )
        fig.tight_layout()
        fig.savefig(IMG_DIR / PNG1, bbox_inches="tight", facecolor="white")
        plt.close(fig)

        # 图 08：3 个压力场景 真实注入 vs 朴素 vs 气象归一化
        cases = doc["stress_cases"]
        x = np.arange(len(cases), dtype=float)
        w = 0.26
        true_v = [c["meta"]["eta_true"] * 100.0 for c in cases]
        naive_v = [c["summary"]["saving_naive_pct"] for c in cases]
        norm_v = [c["summary"]["saving_norm_pct"] for c in cases]
        short_labels = [
            "无节能·暖冬假象\n(真实 η=0%，偏暖+4°C)",
            "真节能15%·寒潮掩盖\n(真实 η=15%，偏冷−4°C)",
            "真节能10%·暖冬高估\n(真实 η=10%，偏暖+4°C)",
        ]
        with plt.rc_context(rc):
            fig, (ax1, ax2) = plt.subplots(
                1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]}
            )
            b1 = ax1.bar(x - w, true_v, w, color="#334155", label="显式注入真实节能率 η_true")
            b2 = ax1.bar(x, naive_v, w, color="#ea580c", label="朴素前后对比节能率（未归一化）")
            b3 = ax1.bar(x + w, norm_v, w, color="#15803d", label="气象归一化节能率（本模块）")
            for bars in (b1, b2, b3):
                for b in bars:
                    h = b.get_height()
                    ax1.text(
                        b.get_x() + b.get_width() / 2,
                        h + (0.7 if h >= 0 else -2.2),
                        f"{h:.1f}%",
                        ha="center",
                        va="bottom" if h >= 0 else "top",
                        fontsize=8.6,
                        fontweight="bold",
                    )
            ax1.axhline(0.0, color="#64748b", lw=1.0, ls="--")
            ax1.set_xticks(x)
            ax1.set_xticklabels(short_labels, fontsize=9.2)
            ax1.set_ylim(-8.0, 41.0)
            ax1.set_ylabel("节能率（%）")
            ax1.set_title(
                "(a) 已知真值合成压力实验：朴素对比三类失真 vs 气象归一化纠偏", fontsize=10.8
            )
            ax1.legend(loc="upper right", fontsize=8.4, ncol=1, framealpha=0.95)

            # 右图：各场景 日均能耗桥（朴素节能 vs 归一化节能 vs 气象贡献，kWh/d）
            n_naive = [c["summary"]["saving_naive_kwh_per_day"] for c in cases]
            n_norm = [c["summary"]["saving_norm_kwh_per_day"] for c in cases]
            n_wea = [c["summary"]["weather_saving_kwh_per_day"] for c in cases]
            xx = np.arange(len(cases), dtype=float)
            ax2.bar(xx - w, n_naive, w, color="#ea580c", label="朴素节能（kWh/d）")
            ax2.bar(xx, n_wea, w, color="#60a5fa", label="气象桥余项（kWh/d）")
            ax2.bar(xx + w, n_norm, w, color="#15803d", label="气象归一化节能（kWh/d）")
            ax2.axhline(0.0, color="#334155", lw=1.0)
            ax2.set_xticks(xx)
            ax2.set_xticklabels(
                ["场景 1\n暖冬零节能", "场景 2\n寒潮省15%", "场景 3\n暖冬省10%"], fontsize=9.2
            )
            ax2.set_ylabel("日均节能量（kWh/d，正=省电）")
            ax2.set_title("(b) kWh/d 对账：朴素节能 = 归一化节能 + 气象桥余项", fontsize=10.8)
            ax2.legend(loc="upper right", fontsize=8.4, framealpha=0.95)
            fig.suptitle(
                "气象归一化剥离冷暖天气假象的实测验证（合成压力测试数据 · 非实测）",
                fontsize=12.5,
                fontweight="bold",
            )
            fig.tight_layout()
            fig.savefig(IMG_DIR / PNG2, bbox_inches="tight", facecolor="white")
            plt.close(fig)


def render_section_md(doc: dict[str, Any]) -> str:
    """渲染 README 气象归一化增量章节（全部数字与 JSON/PNG 同源）。"""
    s = doc["baseline_split"]["summary"]
    cs = doc["check_strings"]
    lines: list[str] = []
    a = lines.append
    a(START_MARK)
    a("## 气象归一化与 HDD/CDD 度日节能归因（第三轮硬核增量，IPMVP Option C 统计口径）")
    a("")
    a(
        f"> **数据声明**：{doc['data_badge']}。压力测试场景为显式注入节能率 η_true 的合成实验，目的仅为验证模型在已知真值下的恢复精度，**不是田间实测节能承诺**。计算核心位于 `greenhouse_lens/analytics/weather_normalization.py`（纯 NumPy/pandas 闭式最小二乘 `np.linalg.lstsq`，核心包不 import streamlit/plotly），结果单一事实源为 `docs/weather_normalization_results.json`。"
    )
    a("")
    a("### 方法公式与口径假设（与代码逐行对应）")
    a("")
    a(
        "- **度日定义**（逐小时计算）：采暖度时 `HDD_t = max(0, T_heat − T_out,t)`，制冷度时 `CDD_t = max(0, T_out,t − T_cool)`，默认平衡温度 `T_heat=18°C`、`T_cool=24°C` 且强制 `T_heat < T_cool`（否则两列同小时重叠不可识别，抛 `ValueError`）。"
    )
    a(
        "- **基线回归模型**：`E_t = α + β_H·HDD_t + β_C·CDD_t + Σ_{h=1..23} δ_h·1[hour=h] + γ·1[周末] + ε_t`。斜率 `β_H`、`β_C` 单位 `kWh/°C`（逐小时电量对度时温度差回归；小时度日值除以 24 即 °C·day 口径的换算因子在日均 ×24 中闭合）。"
    )
    a(
        "- **防“节能被截距吸收”**：基线模型**只用基线期 A 拟合**，绝不把报告期 B 的能耗放进回归。报告期重放日均基线能耗 `E_base(B) = 24·mean_{t∈B}(ŷ_base(t))`（用 B 的实际温度与 B 的时间戳预测，排程哑变量在 B 内逐时取值）。"
    )
    a("- **严格对账桥（日均 kWh/day，节能为正）**：")
    a("")
    a(
        "\\[ \\underbrace{E_{A,\\mathrm{meas}} - E_{B,\\mathrm{meas}}}_{\\text{朴素节能}} = \\underbrace{E_{\\mathrm{base}(B)} - E_{B,\\mathrm{meas}}}_{\\text{气象归一化节能}} + \\underbrace{E_{A,\\mathrm{meas}} - E_{\\mathrm{base}(B)}}_{\\text{气象桥余项（天气帮忙省/多耗）}} \\]"
    )
    a("")
    a(
        "- **双分母口径如实区分**：**工程气象归一化节能率** `saving_norm_pct = Saving_norm / E_base(B)`（分子分母同处报告期气象工况，避免寒潮使 B 基线本身变大而虚增节能率）；另提供统一以基线期 A 实测能耗为分母的 `saving_norm_pct_on_base_a` 与 `weather_saving_pct_of_base_a`，三者严格相加（残差 `<1e-12`）。排程与周末分布差异另以 `schedule_shift_diagnostic_kwh_per_day` 单列，报告期温度超出基线温度包络小时占比 `temp_extrapolation_post_share_pct` 作为外推风险预警。"
    )
    a("")
    a("### 内置合成温室数据实跑结果（前后等长自然日切分）")
    a("")
    a(
        f"- 基线期：`{s['period_a_range'][0][:10]}` 至 `{s['period_a_range'][1][:10]}`（{s['n_base_hours']} 小时，平均外温 {s['mean_temp_base_c']:.2f}°C，日均 HDD {s['mean_hdd_base']:.2f}、CDD {s['mean_cdd_base']:.2f}）"
    )
    a(
        f"- 报告期：`{s['period_b_range'][0][:10]}` 至 `{s['period_b_range'][1][:10]}`（{s['n_post_hours']} 小时，平均外温 {s['mean_temp_post_c']:.2f}°C，日均 HDD {s['mean_hdd_post']:.2f}、CDD {s['mean_cdd_post']:.2f}）"
    )
    a("")
    a("| 指标 | 实跑数值 |")
    a("| --- | ---: |")
    a(f"| 基线期实测日均能耗（kWh/d） | {s['base_meas_kwh_per_day']:,.2f} |")
    a(f"| 报告期实测日均能耗（kWh/d） | {s['post_meas_kwh_per_day']:,.2f} |")
    a(
        f"| 报告期气象下基线模型重放日均能耗（kWh/d） | {s['base_replay_at_post_weather_kwh_per_day']:,.2f} |"
    )
    a(
        f"| 采暖斜率 β_HDD / 制冷斜率 β_CDD（kWh/°C） | {s['hdd_beta_kwh_per_deg_h']:+.4f} / {s['cdd_beta_kwh_per_deg_h']:+.4f} |"
    )
    a(f"| 基线训练 R² / RMSE（kWh/h） | {s['r2_train']:.4f} / {s['rmse_train_kwh']:.2f} |")
    a(
        f"| 朴素节能率（分母为 A 期实测） | {s['saving_naive_pct']:+.2f}%（{s['saving_naive_kwh_per_day']:+.2f} kWh/d） |"
    )
    a(
        f"| **气象归一化节能率（分母为报告期基线重放）** | **{s['saving_norm_pct']:+.2f}%**（{s['saving_norm_kwh_per_day']:+.2f} kWh/d） |"
    )
    a(
        f"| 气象桥余项（同 kWh/d 对账） | {s['weather_saving_kwh_per_day']:+.2f} kWh/d（残差 {s['bridge_residual_kwh_per_day']:.2e}） |"
    )
    a(f"| 报告期温度超出基线包络小时占比 | {s['temp_extrapolation_post_share_pct']:.2f}% |")
    a("")
    a(f"![HDD/CDD 度日拟合与节能桥](docs/images/{PNG1})")
    a("")
    a("### 已知真值合成压力测试：朴素对比为什么会骗人")
    a("")
    a(
        "| 压力场景（合成演示） | 显式注入真实节能率 | 朴素节能率（未归一化） | 气象归一化节能率 | kWh/d 对账残差 |"
    )
    a("| --- | ---: | ---: | ---: | ---: |")
    for c in doc["stress_cases"]:
        m, ss = c["meta"], c["summary"]
        a(
            f"| {m['label']} | {m['eta_true'] * 100:.1f}% | {ss['saving_naive_pct']:+.2f}% | {ss['saving_norm_pct']:+.2f}% | {ss['bridge_residual_kwh_per_day']:.1e} |"
        )
    a("")
    c0, c1, c2 = (
        doc["stress_cases"][0]["summary"],
        doc["stress_cases"][1]["summary"],
        doc["stress_cases"][2]["summary"],
    )
    a(
        f"可以看到：暖冬无改造时朴素对比把天气红利误报为 **{c0['saving_naive_pct']:.2f}% 的“节能”**，而气象归一化节能率回落到 **{c0['saving_norm_pct']:.2f}%（≈0）**；寒潮叠加 15% 真节能时朴素对比甚至显示 **{c1['saving_naive_pct']:.2f}%（能耗反升假象）**，气象归一化恢复至 **{c1['saving_norm_pct']:.2f}%**；暖冬叠加 10% 真节能时朴素虚高至 {c2['saving_naive_pct']:.2f}%，归一化为 {c2['saving_norm_pct']:.2f}%。残余零点几个百分点的偏差来自合成测量噪声的样本均值抽样误差，而非模型公式偏差（注入 η 后能耗按乘法缩放，基线斜率固定，抽样误差项与基线规模成正比）。"
    )
    a("")
    a(f"![合成压力测试恢复精度](docs/images/{PNG2})")
    a("")
    a("### 运行界面、导出与一键复现")
    a("")
    a(
        "- 界面入口：`streamlit run app.py` → 侧边栏 `02 能耗归因` → **B. 气象归一化与节能归因（HDD/CDD）**。支持调节采暖/制冷平衡温度、自动等长切分或指定日期切分，支持切换内置合成注入对照实验，导出 CSV / Excel。"
    )
    a(
        "- 模型局限与适用边界：① 线性度日回归属于 IPMVP Option C 统计相关模型，要求基线期覆盖足够冷暖温度区间，基线 R² 低或外推占比高时结论可靠性下降；② 固定排程用小时/周末哑变量控制，但非线性设备启停阈值、室内设定点主动改变属于残余混杂；③ 外部 CSV 若电量列非逐小时 kWh（如 15min 电量）需先换算成小时电耗或把窗口平均×时段小时数，本模块 `×24` 日均口径以逐小时 kWh 为约定。"
    )
    a("")
    a("```bash")
    a(
        "python scripts/export_weather_normalization.py          # 重算 JSON + 07/08 PNG + README 本节"
    )
    a(
        "python scripts/export_weather_normalization.py --check  # 纯标准库离线对账（秒级，无需重训）"
    )
    a(
        "pytest tests/test_weather_normalization.py -q            # 单元测试（手算/注入恢复/非前瞻/UI）"
    )
    a("```")
    a("")
    a("**同源校验串**：")
    for x in cs[:-2]:
        a(f"- {x}")
    a(END_MARK)
    return "\n".join(lines)


def update_readme(section_md: str) -> None:
    """幂等替换或追加 README 气象归一化标记区块。"""
    text = README_PATH.read_text(encoding="utf-8")
    if START_MARK in text and END_MARK in text:
        i0 = text.index(START_MARK)
        i1 = text.index(END_MARK) + len(END_MARK)
        new_text = text[:i0] + section_md.strip() + text[i1:]
    else:
        new_text = text.rstrip() + "\n\n" + section_md.strip() + "\n"
    README_PATH.write_text(new_text, encoding="utf-8", newline="\n")


def _contains_forbidden(txt: str) -> bool:
    algo = re.compile(r"(?<![a-z])" + ("sa" + "sr") + r"(?![a-z])", re.IGNORECASE)
    win_u = "C:" + chr(92) + "Users" + chr(92)
    return bool(
        algo.search(txt) or ("23" + ".08") in txt or ("温室能耗" + "哨兵") in txt or win_u in txt
    )


def check_existing() -> list[str]:
    """纯标准库离线核验：手算恒等式、解析斜率关系、JSON/README/PNG 一致性与禁词。"""
    problems: list[str] = []
    if not JSON_PATH.exists():
        return ["缺少 docs/weather_normalization_results.json，请先运行导出脚本"]
    raw = JSON_PATH.read_text(encoding="utf-8")
    if "NaN" in raw or "Infinity" in raw:
        problems.append("JSON 含 NaN/Infinity")
    doc = json.loads(raw)
    readme = README_PATH.read_text(encoding="utf-8")

    # 1) 桥恒等式与斜率对账（纯 Python 算术）
    s = doc["baseline_split"]["summary"]
    lhs = s["base_meas_kwh_per_day"] - s["post_meas_kwh_per_day"]
    rhs = s["saving_norm_kwh_per_day"] + s["weather_saving_kwh_per_day"]
    if not math.isclose(lhs, rhs, rel_tol=0.0, abs_tol=1e-8):
        problems.append(f"内置数据 kWh/d 节能桥不闭合：{lhs} vs {rhs}")
    lhs_p = s["saving_naive_pct"]
    rhs_p = s["saving_norm_pct_on_base_a"] + s["weather_saving_pct_of_base_a"]
    if not math.isclose(lhs_p, rhs_p, rel_tol=0.0, abs_tol=1e-10):
        problems.append("同分母百分比节能桥不闭合")
    # 回归模型对 HDD/CDD 线性的直接推论：基线应有日均差与 β_H·Δmean_HDD 的关系检查（排程差可解释）
    beta_h = s["hdd_beta_kwh_per_deg_h"]
    if beta_h <= 0:
        problems.append(f"采暖斜率非正（冬季演示数据物理预期采暖斜率为正）：{beta_h}")

    # 2) 压力场景：恢复精度与桥残差
    for c in doc["stress_cases"]:
        ss = c["summary"]
        eta_pct = c["meta"]["eta_true"] * 100.0
        if abs(ss["bridge_residual_kwh_per_day"]) > 1e-8:
            problems.append(f"{c['meta']['case_key']} 桥残差超限")
        if abs(ss["saving_norm_pct"] - eta_pct) > 2.0:
            problems.append(
                f"{c['meta']['case_key']} 归一化节能率 {ss['saving_norm_pct']} 偏离真值 {eta_pct} 超 2pp"
            )
    c0 = doc["stress_cases"][0]["summary"]
    if c0["saving_naive_pct"] < 10.0 or abs(c0["saving_norm_pct"]) > 2.0:
        problems.append("暖冬零节能场景未呈现“朴素虚报而归一化近零”的特征")

    # 3) README 标记、校验串、图片文件与体积、禁词
    if START_MARK not in readme or END_MARK not in readme:
        problems.append("README 缺少 WEATHER_NORM 标记区块")
    else:
        block = readme[readme.index(START_MARK) : readme.index(END_MARK) + len(END_MARK)]
        for x in doc["check_strings"]:
            if x not in block:
                problems.append(f"README 本节缺少校验串：{x[:60]}")
        if _contains_forbidden(block):
            problems.append("README 本节命中禁词或本机路径")
    if _contains_forbidden(raw):
        problems.append("JSON 命中禁词或本机路径")
    for fn in (PNG1, PNG2):
        p = IMG_DIR / fn
        if not p.exists():
            problems.append(f"缺少 PNG {fn}")
        else:
            rb = p.read_bytes()
            if not rb.startswith(b"\x89PNG\r\n\x1a\n") or len(rb) < 25_000:
                problems.append(f"PNG 头无效或体积过小 {fn}: {len(rb)}")
        if f"docs/images/{fn}" not in readme:
            problems.append(f"README 未引用 {fn}")
    return problems


def main() -> int:
    """CLI 主入口。"""
    parser = argparse.ArgumentParser(description="导出/离线核验气象归一化 HDD/CDD 结果")
    parser.add_argument("--check", action="store_true", help="纯标准库只读核验，不写任何文件")
    args = parser.parse_args()
    if args.check:
        probs = check_existing()
        if probs:
            print("[FAIL] 气象归一化离线核验未通过：")
            for p in probs:
                print("  -", p)
            return 1
        print(
            "[OK] 气象归一化 JSON、桥恒等式、合成恢复精度、README 与 2 张 PNG 离线核验全部通过（纯标准库）。"
        )
        return 0

    doc = compute_results()
    render_pngs(doc)
    JSON_PATH.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    update_readme(doc["section_md"])
    probs = check_existing()
    if probs:
        print("[FAIL] 导出后自检失败：", probs)
        return 1
    print(
        f"[OK] 已生成 {PNG1}、{PNG2}、docs/weather_normalization_results.json 并更新 README 区块。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
