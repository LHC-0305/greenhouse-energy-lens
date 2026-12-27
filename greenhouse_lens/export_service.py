"""Pure export service combining core analytics into Excel workbooks and self-contained HTML reports.

No Streamlit imports: unit tests, CLI examples and UI views all call the exact same functions.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from greenhouse_lens.alerts.service import group_alert_events, merge_records_into_events
from greenhouse_lens.analytics.attribution import ScenarioDelta, simulate_counterfactual
from greenhouse_lens.analytics.kpis import compute_kpis, end_use_summary
from greenhouse_lens.config import APP_NAME_ZH, DATA_DICTIONARY
from greenhouse_lens.plots import (
    fig_anomaly_performance,
    fig_attribution_decomposition,
    fig_counterfactual_scenario,
    fig_energy_overview,
)
from greenhouse_lens.reporting import (
    build_detection_detail_frame,
    build_summary_sheets,
    html_report_bytes,
    to_csv_bytes,
    to_excel_bytes,
)


def build_detection_csv(detection_df: pd.DataFrame) -> bytes:
    """Export model-output detail CSV (timestamp, actual/expected energy, flags, scores).

    Ground-truth label columns are never part of this export.
    """
    detail = build_detection_detail_frame(detection_df)
    return to_csv_bytes(detail)


def build_summary_workbook(
    raw_source: pd.DataFrame,
    display_df: pd.DataFrame,
    detection_metrics: pd.DataFrame,
    attribution: Any | None,
    area_m2: float,
    carbon_factor: float,
    source_note: str,
    analysis_start: pd.Timestamp,
    analysis_end_exclusive: pd.Timestamp,
    alert_records: dict[str, dict[str, str]] | None = None,
) -> bytes:
    """Build multi-sheet Excel workbook (all summary sheets are ground-truth-label free)."""
    df_use = display_df if not display_df.empty else raw_source
    kpi = compute_kpis(df_use, df_use, area_m2=area_m2, carbon_factor_kg_per_kwh=carbon_factor)
    eu = end_use_summary(df_use)
    required_det_cols = {
        "anomaly_flag",
        "expected_energy_kwh",
        "anomaly_score",
        "temp_deviation_c",
        "vote_count",
        "rule_flag",
        "residual_flag",
        "isolation_flag",
    }
    has_det = required_det_cols.issubset(display_df.columns)
    if has_det:
        all_events = group_alert_events(display_df, area_m2=area_m2, merge_gap_hours=0)
        merged_events = merge_records_into_events(all_events, alert_records or {})
    else:
        merged_events = None

    attr_metrics = dict(attribution.metrics) if attribution is not None else None
    perm_df = attribution.permutation_importance if attribution is not None else None

    meta_rows = [
        ("平台名称", APP_NAME_ZH),
        ("数据来源说明", source_note),
        ("统计面积 (m²)", f"{area_m2:,.1f}"),
        ("演示电网排放因子 (kgCO₂/kWh)", f"{carbon_factor:.3f}（演示设定值，非官方指定因子）"),
        (
            "展示时段窗口",
            f"{analysis_start:%Y-%m-%d %H:%M} 至 {analysis_end_exclusive:%Y-%m-%d %H:%M}（右开区间）",
        ),
        ("KPI 与分项表口径", "基于展示时段窗口内的数据计算"),
        (
            "预警事件表口径",
            "基于展示时段窗口检测输出聚合"
            if has_det
            else "输入未包含完整检测输出列，本簿未含预警事件表",
        ),
        (
            "异常检测指标表口径",
            "基于全量加载序列计算；无合成真值时 TP/FP/FN/Precision 为缺失而非 0",
        ),
        ("桥接与归因口径", "Ridge 统计相关分解，含显式未解释残差；不构成因果节能率"),
        ("数据边界声明", "内置数据为合成演示数据（非实测）；本工作簿不包含合成事后标签列"),
    ]
    dict_df = pd.DataFrame(DATA_DICTIONARY).drop(columns=["column"], errors="ignore")
    sheets = build_summary_sheets(
        kpi,
        eu,
        detection_metrics.copy(),
        attr_metrics,
        perm_df,
        merged_events,
        meta_rows,
        dict_df,
    )
    for sname, sdf in sheets.items():
        leaked = [c for c in sdf.columns if str(c).startswith("synthetic_anomaly")]
        if leaked:
            raise RuntimeError(f"导出安全断言失败：工作表 {sname} 含事后标签列 {leaked}")
    return to_excel_bytes(sheets)


def build_html_report(
    raw_source: pd.DataFrame,
    display_df: pd.DataFrame,
    detection: Any,
    attribution: Any | None,
    area_m2: float,
    carbon_factor: float,
    source_note: str,
) -> bytes:
    """Build offline self-contained HTML report with 2–4 static CJK PNG figures (never leaks figures)."""
    df_use = display_df if not display_df.empty else raw_source
    kpi = compute_kpis(df_use, df_use, area_m2=area_m2, carbon_factor_kg_per_kwh=carbon_factor)
    n_full = len(raw_source)
    n_test = min(max(24, int(n_full * 0.2)), max(n_full - 48, 1))

    kpis = [
        ("时段总电量 (kWh)", f"{kpi['total_energy_kwh']:,.2f}"),
        ("单位面积强度 (kWh/m²)", f"{kpi['energy_intensity_kwh_m2']:,.3f}"),
        ("估算碳排放 (tCO₂，演示因子)", f"{kpi['carbon_tonnes_estimate']:,.2f}"),
        (
            "融合标记小时数 (h)",
            str(kpi["anomaly_hours"]) if kpi["anomaly_hours"] is not None else "—",
        ),
    ]
    figures: list[tuple[str, Any]] = []
    tables: list[tuple[str, pd.DataFrame]] = []
    try:
        figures.append(
            ("图 1 能耗结构与时序节律", fig_energy_overview(df_use, source_note=source_note))
        )
        if attribution is not None and n_test >= 1:
            figures.append(
                (
                    "图 2 驱动因素加法桥接与置换重要性",
                    fig_attribution_decomposition(
                        attribution,
                        raw_source,
                        np.arange(n_full - n_test, n_full),
                        source_note=source_note,
                        scope_label=f"后 20% 留出时段（{n_test} h）",
                    ),
                )
            )
        figures.append(
            ("图 3 通用异常检测器表现", fig_anomaly_performance(detection, source_note=source_note))
        )
        if attribution is not None:
            cf = simulate_counterfactual(
                attribution, raw_source, ScenarioDelta(outdoor_temp_delta_c=-5.0)
            )
            cf_sum_df = pd.DataFrame(
                [
                    {
                        "preset": "current",
                        "delta_mean_kwh_per_hour": cf.summary["delta_mean_kwh_per_hour"],
                        "ood_row_share_pct": cf.summary["ood_row_share_pct"],
                    }
                ]
            )
            figures.append(
                (
                    "图 4 反事实情景推演（统计相关，非因果）",
                    fig_counterfactual_scenario(cf.hourly, cf_sum_df, source_note=source_note),
                )
            )

        tables.append(
            (
                "时段 KPI 汇总（展示窗口）",
                pd.DataFrame([{"指标": k, "数值": v} for k, v in kpi.items() if v is not None]),
            )
        )
        tables.append(("异常检测指标（全量序列口径）", detection.metrics.copy()))
        if attribution is not None:
            tables.append(
                (
                    "归因模型精度指标",
                    pd.DataFrame([{"指标": k, "数值": v} for k, v in attribution.metrics.items()]),
                )
            )
        notes = [
            "来源横幅：" + source_note,
            "电量守恒恒等式：内置合成数据的六个分项电量之和等于总电量（误差为浮点机器精度量级，非现场实测）。",
            "KPI 公式：单位面积能耗强度 = 总电量 / 温室面积；估算碳排放 = 总电量 × 电网排放因子 ÷ 1000。",
            "归因桥接公式：Y_hat(x) = β0 + Σ β_j (x_j − ref_j)；分组效应 + 参考点预测 = 模型预测均值，实际 − 模型预测 = 未解释残差。",
            "归因模型使用外生气象/设定/排程白名单特征，不使用室内温度或分项电耗解释总电量（防反向因果捷径）。",
            "异常检测融合：规则阈值、外生 HGB 期望基线 + MAD 稳健残差/恒值检测、上下文孤立森林三路投票。",
            "融合检出小时超额电量估计 = Σ_{融合检出小时} max(0, E_实际 − E_期望基线)。",
            "外部 CSV 无合成真值标签时不计算 Precision/Recall/F1（表中以 — 表示缺失），绝不编造为 0。",
            "开源边界：本仓库为纯离线统计与机器学习演示，不连接 PLC 或现场控制器，不包含第三方专有核心算法。",
        ]
        return html_report_bytes(
            APP_NAME_ZH + " · 分析报告",
            f"面积 {area_m2:,.0f} m² ｜ 演示电网因子 {carbon_factor:.3f} kgCO₂/kWh ｜ 自包含离线报告（无外部脚本请求）",
            kpis,
            figures,
            tables,
            notes,
        )
    finally:
        for _, fig in figures:
            plt.close(fig)
