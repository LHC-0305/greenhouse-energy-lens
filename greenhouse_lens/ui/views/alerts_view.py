"""04 Alert center page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from greenhouse_lens.alerts.service import (
    apply_alert_update,
    ensure_alert_records,
    group_alert_events,
    merge_records_into_events,
    records_audit_table,
)
from greenhouse_lens.config import ALERT_STATUSES, SEVERITY_ORDER
from greenhouse_lens.ui.common import render_talking_points, show_chart, show_df, to_utf8_csv_bytes
from greenhouse_lens.ui.context import AppContext
from greenhouse_lens.viz.charts import alert_context_fig


def render(ctx: AppContext) -> None:
    st.header("04 预警中心")
    st.caption(
        "将连续检出的异常小时聚合为可跟进的事件，提供证据回放、启发式分类与人工巡检建议。处置状态仅保存在当前会话内存（session_state），服务重启或会话结束后清空，不写入磁盘。"
    )

    flash = st.session_state.pop("alert_flash", None)
    if flash:
        st.success(flash)

    merge_gap = st.slider(
        "合并相邻事件的最大间隔（小时，0 = 仅合并严格连续小时）",
        min_value=0,
        max_value=3,
        value=0,
        key="alert_merge_gap",
    )
    all_events = group_alert_events(
        ctx.detection.data, area_m2=ctx.area_m2, merge_gap_hours=merge_gap
    )
    records = ensure_alert_records(all_events, st.session_state.get("alert_records"))
    st.session_state["alert_records"] = records

    # Filter by time overlap with the analysis window while retaining full-series positions.
    period_events = all_events.loc[
        (all_events["start_time"] < ctx.analysis_end_exclusive)
        & (all_events["end_time"] > ctx.analysis_start)
    ].copy()
    merged_period = merge_records_into_events(period_events, records)

    f1, f2, f3, f4 = st.columns(4)
    sev_filter = f1.multiselect(
        "风险等级（留空 = 全部）", SEVERITY_ORDER, key="alert_filter_severity"
    )
    status_filter = f2.multiselect(
        "处置状态（留空 = 全部）", ALERT_STATUSES, key="alert_filter_status"
    )
    type_options = (
        sorted(merged_period["primary_type"].unique().tolist()) if not merged_period.empty else []
    )
    type_filter = f3.multiselect("启发式类型（留空 = 全部）", type_options, key="alert_filter_type")
    min_risk = f4.slider("最低风险指数", 0, 100, 0, key="alert_filter_min_risk")

    filtered = merged_period.copy()
    if sev_filter:
        filtered = filtered.loc[filtered["severity"].isin(sev_filter)]
    if status_filter:
        filtered = filtered.loc[filtered["status"].isin(status_filter)]
    if type_filter:
        filtered = filtered.loc[filtered["primary_type"].isin(type_filter)]
    filtered = (
        filtered.loc[filtered["risk_index"] >= min_risk]
        .sort_values(["risk_index", "start_time"], ascending=[False, True])
        .reset_index(drop=True)
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("筛选后事件数", f"{len(filtered)}")
    k2.metric(
        "待确认", f"{int((filtered['status'] == '待确认').sum()) if not filtered.empty else 0}"
    )
    high_count = int(filtered["severity"].isin(["高", "严重"]).sum()) if not filtered.empty else 0
    k3.metric("高风险 / 严重", f"{high_count}")
    k4.metric(
        "异常小时合计", f"{int(filtered['flagged_hours'].sum()) if not filtered.empty else 0} h"
    )
    excess_sum = float(filtered["estimated_excess_kwh"].sum()) if not filtered.empty else 0.0
    k5.metric("估算超额电量", f"{excess_sum:,.1f} kWh")

    table_view = filtered[
        [
            "event_id",
            "start_time",
            "duration_hours",
            "severity",
            "risk_index",
            "primary_type",
            "status",
            "estimated_excess_kwh",
            "owner",
        ]
    ].copy()
    table_view.columns = [
        "事件编号",
        "开始时间",
        "跨度(h)",
        "等级",
        "风险指数",
        "启发式类型",
        "状态",
        "超额电量(kWh)",
        "跟进人",
    ]
    show_df(
        table_view,
        column_config={
            "开始时间": st.column_config.DatetimeColumn(format="MM-DD HH:mm"),
            "跨度(h)": st.column_config.NumberColumn(format="%.1f"),
            "风险指数": st.column_config.NumberColumn(format="%.1f"),
            "超额电量(kWh)": st.column_config.NumberColumn(format="%.1f"),
        },
        key="alerts_table",
    )
    st.caption(
        "风险指数（0–100，非概率）= 0.45×融合强度 + 0.25×单位时长超额负荷 + 0.20×持续跨度 + 0.10×最大室温偏差，用于排队优先级。"
        "启发式类型按当前规则打分判断，仅辅助分拣，不等同于根因诊断。"
    )

    if filtered.empty:
        st.info(
            "当前筛选条件下没有预警事件。可放宽筛选条件、调整分析时段，或在左侧切换为高召回模式。"
        )
    else:
        ids = filtered["event_id"].tolist()
        by_id = filtered.set_index("event_id")
        previous_id = st.session_state.get("alert_selected_id")
        default_index = ids.index(previous_id) if previous_id in ids else 0
        selected_id = st.selectbox(
            "选择预警事件查看证据与处置",
            ids,
            index=default_index,
            format_func=lambda eid: (
                f"{eid} ｜ {by_id.loc[eid, 'severity']} ｜ 风险 {by_id.loc[eid, 'risk_index']:.1f} ｜ "
                f"{by_id.loc[eid, 'primary_type']} ｜ {pd.Timestamp(by_id.loc[eid, 'start_time']).strftime('%m-%d %H:%M')}"
            ),
            key="alert_selected_id",
        )
        row = by_id.loc[selected_id].copy()
        row["event_id"] = selected_id
        current_record = records.get(selected_id, {"status": "待确认", "owner": "", "note": ""})

        left, right = st.columns([1.2, 1])
        with left:
            show_chart(
                alert_context_fig(ctx.detection.data, row, ctx.source_note),
                key="alert_context_chart",
            )
        with right:
            st.subheader(f"{selected_id} · {row['severity']}风险")
            st.markdown(
                f"- **时间窗口**：{pd.Timestamp(row['start_time']).strftime('%Y-%m-%d %H:%M')} 至 "
                f"{pd.Timestamp(row['end_time']).strftime('%Y-%m-%d %H:%M')}（跨度 {row['duration_hours']:.1f}h，检出 {int(row['flagged_hours'])}h）\n"
                f"- **启发式类型**：{row['primary_type']}\n"
                f"- **触发方法**：{row['methods_triggered']}（窗口内最高 {int(row['max_votes'])}/3 票）\n"
                f"- **电量与温差**：小时峰值 {row['peak_energy_kwh']:.1f} kWh，估算超额 {row['estimated_excess_kwh']:.1f} kWh，最大室温偏差 {row['max_abs_temp_dev_c']:.2f}°C"
            )
            st.markdown("**证据摘要**")
            for item in str(row["evidence"]).split(" | "):
                st.markdown(f"- {item}")
            st.markdown("**建议人工巡检步骤**")
            for item in str(row["inspection_advice"]).split(" | "):
                st.markdown(f"- {item}")

        with st.form(key=f"alert_form_{selected_id}", clear_on_submit=False):
            st.markdown("**人工处置记录（仅当前会话）**")
            c_a, c_b = st.columns(2)
            status_now = current_record.get("status", "待确认")
            status = c_a.selectbox(
                "处置状态",
                ALERT_STATUSES,
                index=ALERT_STATUSES.index(status_now) if status_now in ALERT_STATUSES else 0,
                key=f"form_status_{selected_id}",
            )
            owner = c_b.text_input(
                "跟进人（可选）",
                value=str(current_record.get("owner", "")),
                placeholder="例如：值班员 A",
                key=f"form_owner_{selected_id}",
            )
            note = st.text_area(
                "巡检记录 / 处理结论（可选）",
                value=str(current_record.get("note", "")),
                placeholder="例如：现场检查为补光灯接触器粘连，已断开支路并联系电工更换。",
                key=f"form_note_{selected_id}",
            )
            submitted = st.form_submit_button("保存处置记录", key=f"form_submit_{selected_id}")
            if submitted:
                st.session_state["alert_records"] = apply_alert_update(
                    st.session_state.get("alert_records", {}), selected_id, status, owner, note
                )
                st.session_state["alert_flash"] = f"已保存 {selected_id}：状态 = {status}"
                st.rerun()

    d_col, r_col = st.columns(2)
    export_columns = [
        "event_id",
        "start_time",
        "end_time",
        "duration_hours",
        "flagged_hours",
        "risk_index",
        "severity",
        "primary_type",
        "max_votes",
        "methods_triggered",
        "estimated_excess_kwh",
        "status",
        "owner",
        "note",
        "updated_at",
    ]
    d_col.download_button(
        "导出当前筛选预警 CSV（含状态与备注）",
        data=to_utf8_csv_bytes(filtered.loc[:, export_columns]),
        file_name="alert_events_export.csv",
        mime="text/csv",
        key="download_alerts_csv",
    )
    audit_ids = set(all_events["event_id"].tolist()) if not all_events.empty else set()
    current_audit = {
        k: v for k, v in st.session_state.get("alert_records", {}).items() if k in audit_ids
    }
    r_col.download_button(
        "导出当前数据处置台账 CSV",
        data=to_utf8_csv_bytes(records_audit_table(current_audit)),
        file_name="alert_workflow_audit.csv",
        mime="text/csv",
        key="download_alert_audit_csv",
    )
    if st.button("重置当前会话全部处置记录", key="reset_alert_records"):
        st.session_state["alert_records"] = {}
        st.session_state["alert_flash"] = "已清空当前会话中的全部人工处置记录。"
        st.rerun()

    render_talking_points(
        [
            "异常检测器按小时输出布尔标签，但运维人员处理的是“一次事件”；平台把相邻小时聚合成事件，给出持续跨度、峰值负荷与超额电量估算。",
            "每个事件都附带事件前后 ±12 小时的电量与温度回放，避免孤立看一条报警短信无法判断是设定切换、天气变化还是设备故障。",
            "平台严格区分‘异常证据’和‘根因猜测’：左侧展示模型证据，启发式类型与巡检步骤明确标注为辅助分拣建议，不下发控制指令。",
            "V0.1 不引入数据库，处置状态保存在会话内并支持 CSV 归档；SQLite 持久化与审计日志已明确放入后续路线，不虚构企业级工单能力。",
        ]
    )
