"""Static matplotlib figures (Chinese labels, unified palette) for README and HTML export.

Each ``fig_*`` builder calls ``setup_cjk_font()`` internally so figures never render tofu boxes
even if the caller never configured matplotlib fonts. Callers own closing returned figures.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from greenhouse_lens.analytics.attribution import (
    AttributionResult,
    build_decomposition_waterfall,
)
from greenhouse_lens.analytics.kpis import daily_energy_summary
from greenhouse_lens.config import ENERGY_COMPONENT_COLUMNS
from greenhouse_lens.data.schema import has_energy_breakdown
from greenhouse_lens.reporting import setup_cjk_font

C_TEAL = "#0F766E"
C_TEAL_LIGHT = "#14B8A6"
C_BLUE = "#2563EB"
C_AMBER = "#D97706"
C_ORANGE = "#EA580C"
C_RED = "#DC2626"
C_SLATE = "#64748B"
C_DARK = "#134E4A"


def _add_source_footer(fig: Any, source_note: str) -> None:
    fig.text(0.01, 0.012, source_note, fontsize=8.5, color="#64748B", ha="left", va="bottom")


def fig_energy_overview(df: pd.DataFrame, source_note: str = "合成演示数据 · 非实测") -> plt.Figure:
    """Two-panel static figure: 24h mean load/temperature profile and end-use electricity mix."""
    setup_cjk_font()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0))
    fig.suptitle("温室能耗结构与时序节律总览", fontsize=15, fontweight="bold", y=0.97)

    work = df.copy()
    work["hour"] = pd.to_datetime(work["timestamp"]).dt.hour
    prof = work.groupby("hour", as_index=False).agg(
        {"energy_total_kwh": "mean", "indoor_temp_c": "mean", "target_temp_c": "mean"}
    )
    ax1.fill_between(prof["hour"], prof["energy_total_kwh"], color=C_TEAL_LIGHT, alpha=0.18)
    ax1.plot(
        prof["hour"], prof["energy_total_kwh"], color=C_TEAL, linewidth=2.2, label="平均时段电量"
    )
    ax1.set_xlabel("小时（0–23）")
    ax1.set_ylabel("平均时段电量（kWh）")
    ax1.set_xticks(range(0, 24, 3))
    ax1.set_title("典型日逐时平均电量与室内温度（全时段平均）", fontsize=11.5)

    ax1b = ax1.twinx()
    ax1b.grid(False)
    ax1b.plot(
        prof["hour"], prof["indoor_temp_c"], color=C_ORANGE, linewidth=1.8, label="平均室内温度"
    )
    ax1b.plot(
        prof["hour"],
        prof["target_temp_c"],
        color=C_SLATE,
        linestyle="--",
        linewidth=1.4,
        label="目标设定温度",
    )
    ax1b.set_ylabel("温度（°C）")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5, frameon=True)

    ax2.grid(True)
    if has_energy_breakdown(df):
        totals = df[ENERGY_COMPONENT_COLUMNS].sum()
        total_sum = float(totals.sum())
        labels_cn = [
            "采暖等效电耗",
            "制冷等效电耗",
            "补光耗电",
            "通风与环流风机",
            "灌溉泵耗电",
            "除湿/控制及其他",
        ]
        colors = [C_ORANGE, "#0284C7", "#EAB308", C_TEAL_LIGHT, "#6366F1", "#94A3B8"]
        y_pos = np.arange(len(labels_cn))[::-1]
        vals = totals.to_numpy(dtype=float)
        ax2.barh(y_pos, vals, color=colors, alpha=0.9, height=0.62)
        ax2.set_yticks(y_pos, labels=labels_cn, fontsize=9.5)
        ax2.set_xlabel("累计电量（kWh）")
        ax2.set_title("六大分项累计电耗与占比（严格满足分项和=总电量）", fontsize=11.5)
        xmax = max(float(vals.max()), 1.0)
        ax2.set_xlim(0, xmax * 1.32)
        for yp, v in zip(y_pos, vals, strict=True):
            share = v / total_sum * 100.0 if total_sum > 0 else 0.0
            ax2.text(v + xmax * 0.015, yp, f"{v:,.0f}（{share:.1f}%）", va="center", fontsize=8.8)
    else:
        daily = daily_energy_summary(df).tail(14)
        labels_d = pd.to_datetime(daily["date"]).dt.strftime("%m-%d")
        ax2.bar(labels_d, daily["energy_total_kwh"], color=C_TEAL_LIGHT, alpha=0.85)
        ax2.tick_params(axis="x", rotation=45, labelsize=8.5)
        ax2.set_ylabel("日电量（kWh）")
        ax2.set_title("未提供 6 分项电表：改为展示近 14 天日总电量", fontsize=11.5)

    fig.subplots_adjust(left=0.06, right=0.95, top=0.87, bottom=0.13, wspace=0.42)
    _add_source_footer(fig, source_note)
    return fig


def fig_attribution_decomposition(
    attr: AttributionResult,
    df: pd.DataFrame,
    positions: np.ndarray | list[int],
    source_note: str = "合成演示数据 · 非实测",
    scope_label: str | None = None,
) -> plt.Figure:
    """Additive Ridge decomposition bridge + grouped permutation importance."""
    setup_cjk_font()
    wf, summary = build_decomposition_waterfall(attr, df, positions)
    group_rows = wf[wf["measure"] == "relative"].iloc[:-1]
    ref = summary["reference_prediction_kwh"]
    model_mean = summary["model_prediction_kwh"]
    actual_mean = summary["actual_mean_kwh"]
    residual_mean = summary["residual_mean_kwh"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.suptitle(
        "能耗驱动因素统计归因（Ridge 可加分解 + 留出集置换重要性）",
        fontsize=14.5,
        fontweight="bold",
        y=0.97,
    )

    short_map = {
        "通风运行状态": "通风状态",
        "计划补光时段": "计划补光",
        "日内未观测作息代理": "日内作息代理",
        "目标温度设定": "目标温度",
    }
    labels_short = (
        ["参考基准"]
        + [short_map.get(str(lb), str(lb)) for lb in group_rows["label"]]
        + ["模型预测", "未解释残差", "实际均值"]
    )
    # Build explicit bar geometry: [ref_abs] + group_rel + [model_total, resid_rel, actual_total]
    bottoms: list[float] = []
    heights: list[float] = []
    colors: list[float] = []
    value_labels: list[str] = []
    connectors: list[float] = []

    running = ref
    bottoms.append(0.0)
    heights.append(ref)
    colors.append(C_SLATE)
    value_labels.append(f"{ref:.2f}")
    connectors.append(running)

    for v in group_rows["value_kwh"].to_numpy(dtype=float):
        bottoms.append(min(running, running + v))
        heights.append(abs(v))
        colors.append(C_TEAL if v >= 0 else C_AMBER)
        value_labels.append("0.00" if abs(v) < 0.005 else f"{v:+.2f}")
        running += v
        connectors.append(running)

    bottoms.extend([0.0, min(model_mean, actual_mean), 0.0])
    heights.extend([model_mean, abs(residual_mean), actual_mean])
    colors.extend([C_BLUE, C_RED if abs(residual_mean) > 1e-6 else C_SLATE, C_DARK])
    value_labels.extend([f"{model_mean:.2f}", f"{residual_mean:+.2f}", f"{actual_mean:.2f}"])
    connectors.extend([model_mean, actual_mean, actual_mean])

    x = np.arange(len(labels_short))
    bars = ax1.bar(
        x, heights, bottom=bottoms, color=colors, width=0.68, edgecolor="white", linewidth=0.5
    )
    bars[-2].set_hatch("//")
    bars[-2].set_alpha(0.65)
    for i in range(len(labels_short) - 1):
        ax1.plot(
            [x[i] + 0.34, x[i + 1] - 0.34],
            [connectors[i], connectors[i]],
            color="#94A3B8",
            linewidth=0.8,
            linestyle="--",
        )

    for xi, b, h, lab in zip(x, bottoms, heights, value_labels, strict=True):
        ax1.text(
            xi,
            b + h + max(model_mean, actual_mean) * 0.015,
            lab,
            ha="center",
            va="bottom",
            fontsize=8.0,
            rotation=0,
        )

    ax1.set_xticks(x, labels=labels_short, rotation=35, ha="right", fontsize=8.5)
    ax1.set_ylabel("时段平均电量（kWh/小时）")
    ax1.set_ylim(0, max(ref, model_mean, actual_mean) * 1.22)
    scope_txt = scope_label or f"所选 {int(summary['sample_hours'])} h 时段"
    ax1.set_title(f"加法桥接瀑布（{scope_txt}均值，残差显式列出）", fontsize=11)

    perm = attr.permutation_importance.tail(8)
    yp = np.arange(len(perm))
    ax2.barh(yp, perm["importance_mean_kwh"], color=C_TEAL, alpha=0.88, height=0.62)
    ax2.set_yticks(yp, labels=perm["group"], fontsize=9)
    ax2.set_xlabel("打乱该组特征后的 MAE 增量（kWh）")
    ax2.set_title("留出集组别置换重要性（同步打乱保持相位）", fontsize=11)
    xmax = max(float(perm["importance_mean_kwh"].max()), 0.1)
    ax2.set_xlim(0, xmax * 1.25)
    for yi, v in zip(yp, perm["importance_mean_kwh"], strict=True):
        ax2.text(v + xmax * 0.015, yi, f"{v:.3f}", va="center", fontsize=8.5)

    bridge_str = (
        f"恒等式核对：参考 {ref:.3f} + 驱动净效应 {summary['driver_net_effect_kwh']:+.3f} = 模型预测 {model_mean:.3f}；"
        f"未解释残差 {residual_mean:+.3f} 闭合至实际 {actual_mean:.3f} kWh"
    )
    fig.text(0.5, 0.045, bridge_str, ha="center", fontsize=8.8, color="#334155", fontweight="bold")
    fig.subplots_adjust(left=0.055, right=0.97, top=0.87, bottom=0.22, wspace=0.28)
    _add_source_footer(fig, source_note)
    return fig


def fig_anomaly_performance(
    det_result: Any, source_note: str = "合成演示数据 · 非实测"
) -> plt.Figure:
    """Detector Precision/Recall/F1 grouped bars and per-anomaly-type ensemble recall."""
    setup_cjk_font()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    fig.suptitle(
        "通用异常检测器表现（相对合成注入标签的事后评分，非现场实测）",
        fontsize=14.5,
        fontweight="bold",
        y=0.97,
    )

    m = det_result.metrics
    short_labels = ["规则阈值", "稳健残差", "孤立森林", "投票融合"]
    x = np.arange(len(m))
    width = 0.26
    if det_result.has_ground_truth:
        for idx, (col, lab, color) in enumerate(
            [
                ("precision", "Precision", C_BLUE),
                ("recall", "Recall", C_TEAL),
                ("f1", "F1", C_AMBER),
            ]
        ):
            vals = m[col].to_numpy(dtype=float)
            bars = ax1.bar(
                x + (idx - 1) * width, vals, width=width, label=lab, color=color, alpha=0.9
            )
            for b, v in zip(bars, vals, strict=True):
                ax1.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.018,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    rotation=0,
                )
        ax1.set_ylim(0, 1.16)
        ax1.set_ylabel("指标值（0–1）")
    else:
        bars = ax1.bar(x, m["flagged_hours"], color=C_TEAL, width=0.55)
        ax1.bar_label(bars, fmt="%.0f", fontsize=8.5, padding=3)
        ax1.set_ylabel("标记小时数（h）")
    ax1.set_xticks(x, labels=short_labels, fontsize=9.5)
    ax1.set_title(
        "四路口径的精确率 / 召回率 / F1 对比",
        fontsize=11.5,
        pad=28 if det_result.has_ground_truth else 12,
    )
    if det_result.has_ground_truth:
        ax1.legend(
            loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=3, fontsize=8.5, frameon=False
        )

    tm = det_result.type_metrics
    ens = (
        tm[tm["method"] == "ensemble"].sort_values("recall", ascending=True) if not tm.empty else tm
    )
    if not ens.empty:
        yp = np.arange(len(ens))
        ax2.barh(
            yp,
            ens["recall"].to_numpy(dtype=float),
            color=C_TEAL_LIGHT,
            edgecolor=C_TEAL,
            height=0.62,
        )
        ax2.set_yticks(yp, labels=ens["type_label"], fontsize=9)
        ax2.set_xlim(0, 1.22)
        ax2.set_xlabel("融合策略召回率")
        ax2.set_title("融合策略对 6 类注入异常的分类召回率", fontsize=11.5)
        for yi, (_, r) in zip(yp, ens.iterrows(), strict=True):
            ax2.text(
                r["recall"] + 0.02,
                yi,
                f"{r['detected_hours']}/{r['total_hours']}h（{r['recall']:.1%}）",
                va="center",
                fontsize=8.5,
            )
    else:
        ax2.text(
            0.5,
            0.5,
            "外部数据无注入真值\n不计算分类召回率",
            ha="center",
            va="center",
            fontsize=12,
            color=C_SLATE,
        )
        ax2.set_axis_off()

    fig.subplots_adjust(
        left=0.07,
        right=0.96,
        top=0.81 if det_result.has_ground_truth else 0.85,
        bottom=0.14,
        wspace=0.36,
    )
    _add_source_footer(fig, source_note)
    return fig


def fig_counterfactual_scenario(
    cf_hourly: pd.DataFrame,
    season_summary: pd.DataFrame,
    source_note: str = "合成演示数据 · 非实测",
) -> plt.Figure:
    """Counterfactual -5°C scenario: typical 72h curve and cross-season mean delta bars."""
    setup_cjk_font()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.suptitle(
        "反事实情景推演（统计相关预测响应，非因果节能承诺）",
        fontsize=14.5,
        fontweight="bold",
        y=0.97,
    )

    sub = cf_hourly.iloc[:72]
    hours = np.arange(len(sub))
    ax1.plot(
        hours,
        sub["model_baseline_kwh"],
        color=C_SLATE,
        linewidth=1.8,
        label="基准模型预测（原气象）",
    )
    ax1.plot(
        hours,
        sub["model_scenario_kwh"],
        color=C_ORANGE,
        linewidth=2.0,
        label="室外温度 −5°C 情景预测",
    )
    ax1.fill_between(
        hours, sub["model_baseline_kwh"], sub["model_scenario_kwh"], color=C_AMBER, alpha=0.12
    )
    ax1.set_xticks(range(0, 73, 12), labels=[str(i) for i in range(0, 73, 12)])
    ax1.set_xlabel("连续小时（前 72 h 窗口）")
    ax1.set_ylabel("预测电量（kWh/h）")
    ax1.set_title("前 72h 模型预测曲线：原气象 vs 室外温度 −5°C 情景", fontsize=11.5, pad=28)
    ax1.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=2, fontsize=8.5, frameon=False)

    present = set(season_summary["preset"].astype(str))
    canonical = [p for p in ("winter", "transition", "summer") if p in present]
    order = canonical or list(dict.fromkeys(season_summary["preset"].astype(str)))
    name_map = {"winter": "冬季预设", "transition": "过渡季预设", "summer": "夏季预设"}
    s = season_summary.copy()
    s["preset"] = s["preset"].astype(str)
    s = s.set_index("preset").loc[order].reset_index()
    yp = np.arange(len(s))[::-1]
    deltas = s["delta_mean_kwh_per_hour"].to_numpy(dtype=float)
    ax2.barh(yp, deltas, color=[C_ORANGE if d > 0 else C_BLUE for d in deltas], height=0.5)
    ax2.axvline(0, color="#334155", linewidth=1.0)
    ax2.set_yticks(yp, labels=[name_map.get(p, "当前加载数据") for p in s["preset"]], fontsize=9.5)
    ax2.set_xlabel("平均预测电量变化 ΔP（kWh/h）")
    ax2.set_title("各预设 −5°C 室外降温的平均响应与 OOD 占比", fontsize=11.5)
    neg_min = min(float(np.min(deltas)), 0.0)
    pos_max = max(float(np.max(deltas)), 0.0)
    ax2.set_xlim(neg_min * 2.6 - 1.0, max(pos_max * 1.48, 1.5))
    for yi, d, ood in zip(yp, deltas, s["ood_row_share_pct"], strict=True):
        offset = 0.25 if d >= 0 else -0.25
        ha = "left" if d >= 0 else "right"
        ax2.text(d + offset, yi, f"{d:+.3f}（OOD {ood:.2f}%）", va="center", ha=ha, fontsize=8.5)
    ax2.text(
        0.5,
        -0.22,
        "注：OOD 为反事实特征超出训练集最小–最大范围的样本占比，提醒外推风险。",
        transform=ax2.transAxes,
        ha="center",
        fontsize=8,
        color=C_SLATE,
    )

    fig.subplots_adjust(left=0.065, right=0.97, top=0.79, bottom=0.24, wspace=0.28)
    _add_source_footer(fig, source_note)
    return fig
