"""01 Overview page."""

from __future__ import annotations

import streamlit as st

from greenhouse_lens.analytics.kpis import compute_kpis, end_use_summary
from greenhouse_lens.data.schema import has_energy_breakdown
from greenhouse_lens.ui.common import render_hero, render_talking_points, show_chart, show_df
from greenhouse_lens.ui.context import AppContext
from greenhouse_lens.viz.charts import (
    daily_stacked_fig,
    end_use_donut_fig,
    energy_heatmap_fig,
    overview_energy_environment_fig,
    typical_profile_fig,
)


def render(ctx: AppContext) -> None:
    render_hero(
        "01 运行总览",
        "一眼看清负荷规模、气象与室温联动、日内节律和异常落点；所有图表均内嵌数据来源标识。",
    )
    df = ctx.display_df
    if df.empty:
        st.warning("当前分析时段没有数据行，请调整左侧时间范围。")
        return

    breakdown_ok = has_energy_breakdown(df)
    kpi = compute_kpis(
        df,
        df,
        area_m2=ctx.area_m2,
        carbon_factor_kg_per_kwh=ctx.carbon_factor,
        comfort_band_c=2.0,
    )

    cols = st.columns(6)
    cols[0].metric("时段总电量", f"{kpi['total_energy_kwh']:,.0f} kWh")
    cols[1].metric("单位面积能耗", f"{kpi['energy_intensity_kwh_m2']:,.2f} kWh/m²")
    cols[2].metric("峰值小时电量", f"{kpi['peak_hourly_kwh']:,.1f} kWh")
    cols[3].metric("温度达标率 (±2°C)", f"{kpi['comfort_share_pct']:.1f}%")
    if kpi["anomaly_hour_share_pct"] is not None:
        cols[4].metric("异常小时占比", f"{kpi['anomaly_hour_share_pct']:.2f}%")
        cols[5].metric("估算超额电量", f"{float(kpi['estimated_excess_kwh'] or 0.0):,.1f} kWh")
    else:
        cols[4].metric("异常小时占比", "—")
        cols[5].metric("估算超额电量", "—")

    st.caption(
        f"折算间接碳排放约 {kpi['carbon_tonnes_estimate']:.2f} tCO₂（采用左侧设定的演示排放因子 "
        f"{ctx.carbon_factor:.2f} kgCO₂/kWh，非官方因子）；面积参数 {ctx.area_m2:,.0f} m²；"
        "超额电量 = 异常小时 max(0, 实际电量 - 稳健基线) 之和。"
    )

    panel_mode = st.radio(
        "底部环境联动面板",
        ["温度环境", "辐射与通风", "湿度与 CO₂"],
        horizontal=True,
        key="overview_panel_mode",
    )
    show_chart(
        overview_energy_environment_fig(df, panel_mode, ctx.source_note),
        key="overview_energy_env_chart",
    )

    c_left, c_right = st.columns(2)
    with c_left:
        show_chart(
            daily_stacked_fig(df, breakdown_ok, ctx.source_note),
            key="overview_daily_stacked",
        )
    with c_right:
        show_chart(energy_heatmap_fig(df, ctx.source_note), key="overview_heatmap")

    b_left, b_right = st.columns([1, 1.05])
    with b_left:
        if breakdown_ok:
            summary = end_use_summary(df)
            if summary is not None:
                show_chart(end_use_donut_fig(summary, ctx.source_note), key="overview_donut")
        else:
            show_chart(typical_profile_fig(df, ctx.source_note), key="overview_profile_fallback")
            st.caption("未提供完整 6 个分项列，已展示典型日内负荷替代分项环图。")
    with b_right:
        st.subheader("时段内最高负荷 Top 10 小时")
        top = df.nlargest(10, "energy_total_kwh")[
            [
                "timestamp",
                "energy_total_kwh",
                "outdoor_temp_c",
                "indoor_temp_c",
                "target_temp_c",
                "anomaly_flag",
            ]
        ].copy()
        top.columns = ["时间", "电量 (kWh)", "室外 (°C)", "室内 (°C)", "目标 (°C)", "融合异常"]
        top["时间"] = top["时间"].dt.strftime("%m-%d %H:00")
        show_df(
            top,
            column_config={
                "电量 (kWh)": st.column_config.NumberColumn(format="%.2f"),
                "室外 (°C)": st.column_config.NumberColumn(format="%.1f"),
                "室内 (°C)": st.column_config.NumberColumn(format="%.1f"),
                "目标 (°C)": st.column_config.NumberColumn(format="%.1f"),
            },
        )

    with st.expander(
        "未提供分项计量时" if not breakdown_ok else "分项计量口径说明", expanded=False
    ):
        st.markdown(
            "- 6 个分项列之和恒等于总电量（合成数据通过会计恒等式构造），这属于**能量构成核算**，不是机器学习归因。\n"
            "- 采暖与制冷均为**电表侧等效耗电**，模型假设热泵制热 COP=2.6、制冷 COP=3.1；不直接计入燃气、燃煤或生物质燃料热耗。"
        )

    render_talking_points(
        [
            "平台把“总表可观测指标”和“可选分项计量”分开：只接总电表也能做负荷监控与异常预警，有 6 个分项表才展示构成核算。",
            "能耗口径严格限定为电表侧 kWh；若实际温室用燃气锅炉供暖，必须把燃气热耗与电力分开建模，不能混加。",
            "图上每一行和导出的 PNG 都带有数据血缘水印，避免演示截图脱离上下文被误认为实测运行效果。",
            "温度达标率以目标设定 ±2°C 作为演示舒适带；切换设定后的短时热惯性偏差在阈值规则中单独给予缓冲期。",
        ]
    )
