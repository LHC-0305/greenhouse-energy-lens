"""Single source of truth for reproducible synthetic benchmarks and README check strings.

Both ``scripts/export_readme_figures.py`` and README consistency tests call ``run_full_benchmark``
so README tables, JSON snapshots, docs/benchmarks.md and static PNGs can never drift apart.
"""

from __future__ import annotations

import platform
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from greenhouse_lens.analytics.anomaly import DetectorConfig, run_anomaly_detection
from greenhouse_lens.analytics.attribution import (
    ScenarioDelta,
    build_decomposition_waterfall,
    fit_driver_attribution,
    simulate_counterfactual,
)
from greenhouse_lens.analytics.kpis import compute_kpis, end_use_summary
from greenhouse_lens.config import ENERGY_COMPONENT_COLUMNS
from greenhouse_lens.data.generator import generate_synthetic_data

PRESET_ORDER = ("winter", "transition", "summer")
PRESET_CN_SHORT = {"winter": "冬季", "transition": "过渡季", "summer": "夏季"}
PNG_FILES = [
    "01_energy_overview.png",
    "02_attribution_decomposition.png",
    "03_anomaly_performance.png",
    "04_counterfactual_scenario.png",
]


def run_full_benchmark(days: int = 45, seed: int = 42, area_m2: float = 1000.0) -> dict[str, Any]:
    """Run deterministic synthetic energy, attribution and anomaly benchmarks across 3 seasons.

    Returns a dictionary containing a JSON-serializable ``raw`` summary, ``formatted`` strings and
    Markdown rows, ``check_strings`` for README equality tests, and non-serializable ``artifacts``
    (DataFrames and fitted result objects) for static plot rendering.
    """
    presets_artifact: dict[str, dict[str, Any]] = {}
    anomaly_metrics_raw: list[dict[str, Any]] = []
    attr_metrics_raw: list[dict[str, Any]] = []
    conservation_rows: list[dict[str, Any]] = []
    cf_rows: list[dict[str, Any]] = []

    with threadpool_limits(limits=2):
        for preset in PRESET_ORDER:
            df = generate_synthetic_data(preset=preset, days=days, area_m2=area_m2, seed=seed)
            det = run_anomaly_detection(
                df, DetectorConfig(strategy="vote", area_m2=area_m2, random_state=seed)
            )
            attr = fit_driver_attribution(df, seed=seed)
            kpi = compute_kpis(df, det.data, area_m2=area_m2, carbon_factor_kg_per_kwh=0.55)
            cf = simulate_counterfactual(attr, df, ScenarioDelta(outdoor_temp_delta_c=-5.0))
            n = len(df)
            n_test = min(max(24, int(n * 0.2)), n - 48)
            holdout_pos = np.arange(n - n_test, n)
            wf_table, wf_summary = build_decomposition_waterfall(attr, df, holdout_pos)
            eu = end_use_summary(df)

            for r in det.metrics.to_dict("records"):
                anomaly_metrics_raw.append(
                    {
                        "preset": preset,
                        "preset_cn": PRESET_CN_SHORT[preset],
                        "method": str(r["method"]),
                        "method_label": str(r["method_label"]),
                        "tp": int(r["tp"]),
                        "fp": int(r["fp"]),
                        "fn": int(r["fn"]),
                        "flagged_hours": int(r["flagged_hours"]),
                        "precision": float(r["precision"]),
                        "recall": float(r["recall"]),
                        "f1": float(r["f1"]),
                    }
                )

            m = attr.metrics
            attr_metrics_raw.append(
                {
                    "preset": preset,
                    "train_r2": float(m["train_r2"]),
                    "test_r2": float(m["test_r2"]),
                    "train_mae_kwh": float(m["train_mae_kwh"]),
                    "test_mae_kwh": float(m["test_mae_kwh"]),
                    "cv_mae_mean_kwh": float(m["cv_mae_mean_kwh"]),
                    "train_rows": int(m["train_rows"]),
                    "test_rows": int(m["test_rows"]),
                }
            )

            comp_sum = float(df[ENERGY_COMPONENT_COLUMNS].sum().sum())
            total_kwh = float(df["energy_total_kwh"].sum())
            max_hour_diff = float(
                (df[ENERGY_COMPONENT_COLUMNS].sum(axis=1) - df["energy_total_kwh"]).abs().max()
            )
            conservation_rows.append(
                {
                    "preset": preset,
                    "preset_cn": PRESET_CN_SHORT[preset],
                    "hours": int(len(df)),
                    "total_kwh": total_kwh,
                    "component_sum_kwh": comp_sum,
                    "component_diff_kwh": comp_sum - total_kwh,
                    "max_hour_component_diff_kwh": max_hour_diff,
                    "intensity_kwh_m2": float(kpi["energy_intensity_kwh_m2"]),
                    "carbon_tco2_at_055": float(kpi["carbon_tonnes_estimate"]),
                    "anomaly_hours": int(kpi["anomaly_hours"]),
                    "anomaly_share_pct": float(kpi["anomaly_hour_share_pct"]),
                }
            )

            cf_rows.append(
                {
                    "preset": preset,
                    "delta_outdoor_c": -5.0,
                    "delta_mean_kwh_per_hour": float(cf.summary["delta_mean_kwh_per_hour"]),
                    "ood_row_share_pct": float(cf.summary["ood_row_share_pct"]),
                }
            )

            presets_artifact[preset] = {
                "df": df,
                "det": det,
                "attr": attr,
                "kpi": kpi,
                "eu": eu,
                "wf_summary": wf_summary,
                "wf_table": wf_table,
                "holdout_pos": holdout_pos,
                "cf": cf,
                "anomaly_hours_truth": int(df["synthetic_anomaly_flag"].sum()),
                "cf_hourly_first72": cf.hourly.iloc[:72].copy(),
            }

    # Formatted Markdown rows (identical rounding conventions everywhere).
    anom_lookup = {(r["preset"], r["method"]): r for r in anomaly_metrics_raw}
    anom_full_rows_md: list[str] = []
    anom_readme_bold_rows: list[str] = []
    for preset in PRESET_ORDER:
        for mkey in ("rule", "residual", "isolation", "ensemble"):
            r = anom_lookup[(preset, mkey)]
            plain = (
                f"| {preset} | {r['method_label']} | {r['tp']} | {r['fp']} | {r['fn']} | "
                f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |"
            )
            anom_full_rows_md.append(plain)
            if mkey == "ensemble" and preset == "winter":
                anom_readme_bold_rows.append(
                    f"| winter | **投票融合（≥2 票，默认）** | **{r['tp']}** | **{r['fp']}** | "
                    f"**{r['fn']}** | **{r['precision']:.3f}** | **{r['recall']:.3f}** | **{r['f1']:.3f}** |"
                )
            elif mkey in ("rule", "residual", "isolation") and preset == "winter":
                anom_readme_bold_rows.append(plain)
            elif mkey == "ensemble":
                anom_readme_bold_rows.append(
                    f"| {preset} | **投票融合（≥2 票）** | {r['tp']} | {r['fp']} | {r['fn']} | "
                    f"{r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} |"
                )

    attr_md_rows = [
        f"| {r['preset']} | {r['train_r2']:.3f} | {r['test_r2']:.3f} | "
        f"{r['test_mae_kwh']:.3f} | {r['cv_mae_mean_kwh']:.3f} |"
        for r in attr_metrics_raw
    ]
    attr_full_rows_md = [
        f"| {r['preset']} | {r['train_r2']:.3f} | {r['test_r2']:.3f} | {r['test_mae_kwh']:.3f} | "
        f"{r['cv_mae_mean_kwh']:.3f} | {r['train_rows']}/{r['test_rows']} |"
        for r in attr_metrics_raw
    ]
    cons_md_rows = [
        f"| {r['preset']}（{r['preset_cn']}） | {r['hours']:,} | {r['total_kwh']:,.2f} | "
        f"{r['max_hour_component_diff_kwh']:.2e} | {r['intensity_kwh_m2']:.3f} | {r['carbon_tco2_at_055']:.2f} |"
        for r in conservation_rows
    ]

    w = presets_artifact["winter"]
    wsw = w["wf_summary"]
    bridge_line = (
        f"冬季后 20% 留出时段加法桥接对账：参考 {wsw['reference_prediction_kwh']:.3f} + 驱动净效应 "
        f"{wsw['driver_net_effect_kwh']:+.3f} = 模型预测 {wsw['model_prediction_kwh']:.3f}；"
        f"加未解释残差 {wsw['residual_mean_kwh']:+.3f} = 实际均值 {wsw['actual_mean_kwh']:.3f} kWh"
        f"（后 20% 留出时段 {wsw['sample_hours']} 小时均值）"
    )
    w_int = conservation_rows[0]
    winter_kpi_line = (
        f"冬季 {days} 天合成数据总电量 {w_int['total_kwh']:,.2f} kWh，分项最大逐时闭合误差 "
        f"{w_int['max_hour_component_diff_kwh']:.2e} kWh（浮点精度量级），"
        f"单位面积强度 {w_int['intensity_kwh_m2']:.3f} kWh/m²"
    )

    raw_json: dict[str, Any] = {
        "environment": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "params": {"days": days, "area_m2": area_m2, "seed": seed, "strategy": "vote"},
        "anomaly_metrics": anomaly_metrics_raw,
        "attribution_metrics": attr_metrics_raw,
        "conservation": conservation_rows,
        "counterfactual_minus5c": cf_rows,
        "winter_waterfall_summary": {
            k: (int(v) if k == "sample_hours" else float(v)) for k, v in wsw.items()
        },
    }
    formatted = {
        "anom_full_rows_md": anom_full_rows_md,
        "anom_readme_rows_md": anom_readme_bold_rows,
        "attr_md_rows": attr_md_rows,
        "attr_full_rows_md": attr_full_rows_md,
        "cons_md_rows": cons_md_rows,
        "bridge_line": bridge_line,
        "winter_kpi_line": winter_kpi_line,
        "cf_rows_md": [
            f"| {r['preset']} | {r['delta_mean_kwh_per_hour']:+.3f} | {r['ood_row_share_pct']:.2f} |"
            for r in cf_rows
        ],
    }
    check_strings = (
        anom_readme_bold_rows
        + attr_md_rows
        + cons_md_rows
        + [
            bridge_line,
            winter_kpi_line,
            *[f"docs/images/{p}" for p in PNG_FILES],
        ]
    )

    benchmarks_md = to_markdown_benchmark(raw_json, formatted, bridge_line, winter_kpi_line)
    return {
        "raw": raw_json,
        "formatted": formatted,
        "check_strings": check_strings,
        "png_files": PNG_FILES,
        "benchmarks_md": benchmarks_md,
        "artifacts": presets_artifact,
    }


def to_markdown_benchmark(
    raw_json: dict[str, Any],
    formatted: dict[str, Any],
    bridge_line: str,
    winter_kpi_line: str,
) -> str:
    """Render docs/benchmarks.md text (deterministic apart from documented runtime environment line)."""
    env = raw_json["environment"]
    p = raw_json["params"]
    lines = [
        "# 合成演示基准结果（可一键复现）",
        "",
        f"环境：Python {env['python']} · scikit-learn {env['scikit_learn']} · pandas {env['pandas']}",
        f"参数：days={p['days']}，area_m2={int(p['area_m2'])}，seed={p['seed']}，融合策略 vote（至少 2 票）。",
        "",
        "> 口径声明：全部数据来自代码内简化热平衡模拟器；指标仅验证通用算法在该演示分布上的相对行为，"
        "不构成现场实测性能承诺。异常检测指标相对合成注入标签做事后评分。",
        "",
        "## 1. 异常检测（小时级，相对合成注入标签的事后评分）",
        "",
        "| 季节 | 方法 | TP | FP | FN | Precision | Recall | F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        *formatted["anom_full_rows_md"],
        "",
        "## 2. 驱动因素归因（时间顺序后 20% 留出集 + 训练内 5 折 TimeSeriesSplit）",
        "",
        "| 季节 | Train R² | Test R² | Test MAE (kWh) | CV MAE (kWh) | 训练/测试行数 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        *formatted["attr_full_rows_md"],
        "",
        "## 3. 情景推演方向自检（室外温度整体 -5°C，其余模型输入不变）",
        "",
        "| 季节 | 平均预测电量变化 (kWh/h) | 越出训练范围行占比 (%) |",
        "| --- | ---: | ---: |",
        *formatted["cf_rows_md"],
        "",
        "## 4. 能量守恒与 KPI 确定性对账（非模型指标，可手算复核）",
        "",
        "单位面积强度 = 总电量 / 温室面积；估算碳排放 = 总电量 × 演示电网因子 0.55 kgCO₂/kWh ÷ 1000。",
        "",
        "| 预设 | 小时数 | 总电量 (kWh) | 分项最大逐时闭合误差 (kWh) | 单位面积强度 (kWh/m²) | 估算碳排放 (tCO₂) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *formatted["cons_md_rows"],
        "",
        f"- {winter_kpi_line}",
        f"- {bridge_line}",
        "",
    ]
    return "\n".join(lines)
