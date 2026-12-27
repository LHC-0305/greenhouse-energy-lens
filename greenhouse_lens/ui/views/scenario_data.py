"""05 Counterfactual scenario explorer and data provenance page."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from greenhouse_lens.analytics.attribution import ScenarioDelta, simulate_counterfactual
from greenhouse_lens.config import DATA_DICTIONARY, PRESET_CONFIGS
from greenhouse_lens.export_service import (
    build_detection_csv,
    build_html_report,
    build_summary_workbook,
)
from greenhouse_lens.ui.common import (
    data_dictionary_frame,
    exportable_source_frame,
    render_talking_points,
    show_chart,
    show_df,
    template_sample_csv_bytes,
    to_utf8_csv_bytes,
)
from greenhouse_lens.ui.context import AppContext
from greenhouse_lens.viz.charts import counterfactual_fig

_SCENARIO_DEFAULTS: dict[str, Any] = {
    "sc_outdoor_delta": 0.0,
    "sc_solar_mult": 1.0,
    "sc_wind_delta": 0.0,
    "sc_target_delta": 0.0,
    "sc_vent_delta": 0.0,
    "sc_lighting_mode": "保持原计划",
}

_SC_PRESETS: dict[str, dict[str, Any]] = {
    "寒潮降温 6°C 且辐射减弱": {
        "sc_outdoor_delta": -6.0,
        "sc_solar_mult": 0.8,
        "sc_wind_delta": 1.0,
        "sc_target_delta": 0.0,
        "sc_vent_delta": 0.0,
        "sc_lighting_mode": "保持原计划",
    },
    "温度设定上调 2°C": {
        "sc_outdoor_delta": 0.0,
        "sc_solar_mult": 1.0,
        "sc_wind_delta": 0.0,
        "sc_target_delta": 2.0,
        "sc_vent_delta": 0.0,
        "sc_lighting_mode": "保持原计划",
    },
    "白天辐射增强 50%": {
        "sc_outdoor_delta": 0.0,
        "sc_solar_mult": 1.5,
        "sc_wind_delta": 0.0,
        "sc_target_delta": 0.0,
        "sc_vent_delta": 0.0,
        "sc_lighting_mode": "保持原计划",
    },
    "恢复全部基准": dict(_SCENARIO_DEFAULTS),
}


def _apply_scenario_preset(name: str) -> None:
    values = _SC_PRESETS[name]
    for key, value in values.items():
        st.session_state[key] = value


def _render_scenario(ctx: AppContext) -> None:
    st.subheader("模型内反事实情景推演")
    st.warning(
        "口径声明：这里计算的是“保持其他模型输入不变时，已拟合 Ridge 统计模型如何变化”，不是严格因果效应，"
        "也不模拟温室被控对象与控制器之间的完整闭环反馈。通风开度本身是反馈控制变量，其情景解释尤其需要谨慎。"
    )
    att = ctx.attribution
    if att is None:
        st.info("归因模型需要至少 96 行小时数据；当前数据量不足，无法运行模型情景推演。")
        return

    scope = st.radio(
        "推演时段范围",
        ["当前分析时段", "指定单日"],
        horizontal=True,
        key="scenario_scope",
    )
    full = ctx.full_detection_df
    if scope == "指定单日":
        dates = sorted(pd.to_datetime(full["date"]).unique().tolist())
        chosen_date = st.selectbox(
            "选择推演日期",
            dates,
            format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"),
            key="scenario_date",
        )
        scope_df = full.loc[full["date"] == pd.Timestamp(chosen_date)]
    else:
        scope_df = ctx.display_df

    st.markdown("**快捷情景（点击覆盖下方滑块）**")
    button_cols = st.columns(4)
    for col, name in zip(button_cols, _SC_PRESETS, strict=True):
        col.button(
            name,
            key=f"sc_preset_btn_{name}",
            on_click=_apply_scenario_preset,
            args=(name,),
        )

    for key, default in _SCENARIO_DEFAULTS.items():
        st.session_state.setdefault(key, default)

    s1, s2 = st.columns(2)
    outdoor_delta = s1.slider("室外温度变化 ΔT (°C)", -10.0, 10.0, step=0.5, key="sc_outdoor_delta")
    solar_mult = s1.slider("太阳辐射倍率", 0.0, 2.0, step=0.05, key="sc_solar_mult")
    wind_delta = s1.slider("风速变化 (m/s)", -2.0, 6.0, step=0.2, key="sc_wind_delta")
    target_delta = s2.slider("目标温度设定调整 (°C)", -4.0, 4.0, step=0.25, key="sc_target_delta")
    vent_delta = s2.slider("通风开度调整（百分点）", -40.0, 40.0, step=2.0, key="sc_vent_delta")
    light_mode_label = s2.selectbox(
        "补光计划情景",
        ["保持原计划", "强制全时段关闭补光计划", "强制全时段开启补光计划"],
        key="sc_lighting_mode",
    )
    light_mode_map = {
        "保持原计划": "keep",
        "强制全时段关闭补光计划": "off",
        "强制全时段开启补光计划": "on",
    }
    scenario = ScenarioDelta(
        outdoor_temp_delta_c=float(outdoor_delta),
        solar_multiplier=float(solar_mult),
        wind_speed_delta_ms=float(wind_delta),
        target_temp_delta_c=float(target_delta),
        ventilation_delta_pct=float(vent_delta),
        lighting_mode=light_mode_map[light_mode_label],
    )
    result = simulate_counterfactual(att, scope_df, scenario)
    summary = result.summary

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("基准实际均值", f"{summary['baseline_actual_mean_kwh']:.2f} kWh/h")
    c2.metric("模型基准均值", f"{summary['baseline_model_mean_kwh']:.2f} kWh/h")
    c3.metric("情景模型均值", f"{summary['scenario_model_mean_kwh']:.2f} kWh/h")
    c4.metric("窗口累计模型差值", f"{summary['delta_total_kwh_over_window']:+,.1f} kWh")
    c5.metric("相对模型基准变化", f"{summary['delta_pct_vs_model_baseline']:+.2f}%")

    if summary["ood_row_share_pct"] > 0:
        st.warning(
            f"外推提示：{summary['ood_hours']}/{summary['hours']} 小时（{summary['ood_row_share_pct']:.1f}%）"
            "至少一个模型特征超出训练观测的最小–最大值区间，线性外推误差可能显著放大。"
        )
    else:
        st.success(
            "范围内插提示：所有模型输入均落在训练观测的最小–最大范围内（仍不等于因果保证）。"
        )

    show_chart(counterfactual_fig(result.hourly, ctx.source_note), key="scenario_result_chart")

    with st.expander("查看各特征超出训练范围的比例与数值边界"):
        ood_table = result.ood_by_feature.copy()
        ood_table["feature"] = ood_table["feature"].map(lambda f: f"{f}")
        show_df(ood_table)

    scenario_export = result.hourly.copy()
    scenario_export["timestamp"] = pd.to_datetime(scenario_export["timestamp"]).dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    st.download_button(
        "下载逐小时情景推演结果 CSV",
        data=to_utf8_csv_bytes(scenario_export),
        file_name="counterfactual_scenario_results.csv",
        mime="text/csv",
        key="download_scenario_csv",
    )

    render_talking_points(
        [
            "情景推演对比的是“模型基准预测 vs 情景模型预测”，同时单独展示历史实际均值作为参照，避免把模型原有残差混成情景收益。",
            "每次推演都检查训练特征最小–最大值范围并给出外推警告；例如把太阳辐射调到两倍，冬季某些时段会超出训练上限，平台会明确提示不可过度解读。",
            "方法边界说清楚：线性回归情景适合做统一假设下的量级敏感性讨论，不能替代 CFD 或闭环能耗仿真来承诺节能量。",
        ]
    )


def _render_quality(ctx: AppContext) -> None:
    st.subheader("数据血缘与质量报告")
    full = ctx.full_detection_df
    start = pd.to_datetime(full["timestamp"]).min().strftime("%Y-%m-%d %H:%M")
    end = pd.to_datetime(full["timestamp"]).max().strftime("%Y-%m-%d %H:%M")

    if ctx.source_kind == "synthetic":
        preset_cfg = PRESET_CONFIGS.get(
            str(ctx.upload_meta.get("preset", "winter")), PRESET_CONFIGS["winter"]
        )
        rows = [
            ("数据来源", "代码实时生成的物理启发合成数据（is_synthetic=True）"),
            ("季节场景", preset_cfg["label"]),
            ("随机种子 seed", ctx.upload_meta.get("seed", 42)),
            ("温室面积参数", f"{ctx.area_m2:,.0f} m²（用于能耗缩放与强度归一）"),
            ("时间跨度与行数", f"{start} 至 {end}，共 {len(full):,} 个逐小时时段"),
            (
                "能耗口径",
                "电表侧 kWh；热泵制热 COP 假设 2.6，制冷 COP 假设 3.1；不含燃气等燃料直接热耗",
            ),
            (
                "热惯性设定",
                "一阶温度惯性 + 围护传热/太阳得热/通风换气简化平衡；非 CFD、未经实测标定",
            ),
            (
                "合成异常注入",
                f"{int(full['synthetic_anomaly_flag'].sum())} 小时，覆盖 6 类不同机理事件，标签只供事后评分",
            ),
            ("数据集指纹", ctx.dataset_key),
        ]
        info_df = pd.DataFrame(rows, columns=["项目", "说明"])
        info_df["项目"] = info_df["项目"].astype(str)
        info_df["说明"] = info_df["说明"].astype(str)
        show_df(info_df)
    else:
        st.markdown(
            f"- **上传文件名**：`{ctx.upload_meta.get('filename', 'unknown.csv')}`\n"
            f"- **文件大小**：{ctx.upload_meta.get('bytes', 0):,} bytes\n"
            f"- **SHA-256 指纹**：`{ctx.upload_meta.get('sha256', '')}`"
        )
        report = ctx.import_report or {}
        stats = report.get("stats", {})
        stat_rows = [{"清洗统计项": str(k), "数值": str(v)} for k, v in stats.items()]
        st.markdown("**清洗与校验统计**")
        show_df(pd.DataFrame(stat_rows))
        warnings_list = report.get("warnings", [])
        if warnings_list:
            st.markdown("**校验警告与已执行的清洗动作（透明披露）**")
            for item in warnings_list:
                st.warning(item)
        else:
            st.success("未触发任何清洗警告，所有必需列与时间间隔检查通过。")
        st.error(
            "安全提醒：导入外部 CSV 时会强制剥离 synthetic_anomaly_flag / type 并设置 is_synthetic=False。"
            "请勿将第三方保密数据、未获授权的第三方数据上传到任何公网部署实例。"
        )

    numeric_cols = [
        c
        for c in [
            "energy_total_kwh",
            "outdoor_temp_c",
            "indoor_temp_c",
            "target_temp_c",
            "solar_radiation_wm2",
            "ventilation_rate_pct",
            "lighting_kw",
        ]
        if c in full.columns
    ]
    desc = full[numeric_cols].describe(percentiles=[0.05, 0.5, 0.95]).round(2).T
    desc.index.name = "字段"
    st.markdown("**核心数值字段分布摘要**")
    show_df(desc.reset_index())


def _render_downloads(ctx: AppContext) -> None:
    st.subheader("下载与数据字典")
    include_gt = ctx.source_kind == "synthetic"
    export_df = exportable_source_frame(ctx.source_raw, include_ground_truth=include_gt)
    st.markdown(
        f"导出当前完整加载数据集（{len(export_df):,} 行 × {len(export_df.columns)} 列，UTF-8 BOM 编码，Excel 可直接打开中文）。"
        + ("内置合成数据保留注入标签供教学复盘。" if include_gt else "外部数据不含合成标签。")
    )

    c1, c2 = st.columns(2)
    c1.download_button(
        "下载当前完整数据 CSV",
        data=to_utf8_csv_bytes(export_df),
        file_name="synthetic_dataset_full.csv" if include_gt else "external_dataset_cleaned.csv",
        mime="text/csv",
        key="download_full_source_csv",
    )
    c2.download_button(
        "下载 48 行外部导入格式样例 CSV（合成值）",
        data=template_sample_csv_bytes(),
        file_name="csv_format_sample_48rows.csv",
        mime="text/csv",
        key="download_template_csv",
    )
    st.download_button(
        "下载数据字典 CSV",
        data=to_utf8_csv_bytes(data_dictionary_frame()),
        file_name="data_dictionary.csv",
        mime="text/csv",
        key="download_data_dict_csv",
    )

    st.divider()
    st.markdown("**模型分析结果导出（Excel 多表汇总 / 逐时检出明细 CSV / 离线图文 HTML 报告）**")
    st.caption(
        "以下导出由核心模块直接生成（内存字节流，不在服务器本地落盘），均不附带合成事后真值列；"
        "外部数据无真值时指标保留为空而非 0。"
    )
    ec1, ec2 = st.columns(2)
    ec1.download_button(
        "下载分析汇总 Excel（KPI / 分项 / 归因 / 异常 / 预警台账）",
        data=build_summary_workbook(
            ctx.source_raw,
            ctx.display_df,
            ctx.detection.metrics,
            ctx.attribution,
            ctx.area_m2,
            ctx.carbon_factor,
            ctx.source_note,
            ctx.analysis_start,
            ctx.analysis_end_exclusive,
            st.session_state.get("alert_records"),
        ),
        file_name="greenhouse_analysis_summary.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="download_summary_excel",
    )
    ec2.download_button(
        "下载展示时段逐时检测明细 CSV（含期望电量/残差/票数）",
        data=build_detection_csv(ctx.display_df),
        file_name="hourly_detection_detail.csv",
        mime="text/csv",
        key="download_hourly_detection_csv",
    )

    want_html = st.checkbox(
        "生成离线图文 HTML 分析报告（内嵌 2–4 张中文高清图，首次约数秒，可断网打开）",
        value=False,
        key="gen_html_report_checkbox",
    )
    if want_html:
        try:
            html_bytes = build_html_report(
                ctx.source_raw,
                ctx.display_df,
                ctx.detection,
                ctx.attribution,
                ctx.area_m2,
                ctx.carbon_factor,
                ctx.source_note,
            )
            st.download_button(
                "下载自包含 HTML 分析报告",
                data=html_bytes,
                file_name="greenhouse_analysis_report.html",
                mime="text/html",
                key="download_html_report",
            )
        except Exception as exc:
            st.error(f"HTML 报告生成失败：{type(exc).__name__}: {exc}")

    st.divider()

    st.markdown("**完整字段与口径说明**")
    show_df(data_dictionary_frame())
    with st.expander("外部 CSV 必填列与单位约束速查"):
        required_rows = [
            {"字段名": item["column"], "单位": item["unit"], "口径": item["description"]}
            for item in DATA_DICTIONARY
            if item["required"] == "是"
        ]
        show_df(pd.DataFrame(required_rows))


def render(ctx: AppContext) -> None:
    st.header("05 情景推演与数据")
    tab_scenario, tab_quality, tab_download = st.tabs(
        ["反事实情景推演", "数据源与质量报告", "下载中心与数据字典"]
    )
    with tab_scenario:
        _render_scenario(ctx)
    with tab_quality:
        _render_quality(ctx)
    with tab_download:
        _render_downloads(ctx)
