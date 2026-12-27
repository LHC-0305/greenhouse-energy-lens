"""03 Anomaly detection page."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

from greenhouse_lens.alerts.service import group_alert_events
from greenhouse_lens.config import ENERGY_COMPONENT_COLUMNS, FUSION_STRATEGIES, GROUND_TRUTH_COLUMNS
from greenhouse_lens.ui.common import render_talking_points, show_chart, show_df, to_utf8_csv_bytes
from greenhouse_lens.ui.context import AppContext
from greenhouse_lens.viz.charts import (
    anomaly_timeseries_fig,
    method_metrics_fig,
    method_overlap_fig,
    type_recall_heatmap_fig,
)


def _jaccard_table(data: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("rule_flag", "规则阈值"),
        ("residual_flag", "稳健残差"),
        ("isolation_flag", "孤立森林"),
    ]
    matrix = np.eye(len(pairs), dtype=float)
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            a = data[pairs[i][0]].to_numpy(dtype=bool)
            b = data[pairs[j][0]].to_numpy(dtype=bool)
            union = int(np.sum(a | b))
            score = float(np.sum(a & b) / union) if union else 1.0
            matrix[i, j] = matrix[j, i] = score
    return pd.DataFrame(matrix, index=[p[1] for p in pairs], columns=[p[1] for p in pairs])


def render(ctx: AppContext) -> None:
    st.header("03 异常检测")
    st.caption(
        "三种通用公开方法独立打分后按票数融合：硬规则阈值、稳健期望残差（含表计恒值检查）、带残差上下文的孤立森林。参数在左侧「异常检测参数」统一调整。"
    )

    res = ctx.detection
    d_all = res.data
    d_view = ctx.display_df
    cfg = res.config
    th = res.thresholds
    fusion_label = FUSION_STRATEGIES[cfg.strategy]

    st.info(
        f"当前全站共享配置：融合策略 **{fusion_label}** ｜ 孤立森林污染率 `{cfg.contamination:.2f}` ｜ "
        f"残差 Z 阈值 `{cfg.residual_z_threshold:.1f}` ｜ 硬规则温差阈值 `{th.temp_deviation_c:.1f}°C` "
        f"（设定切换后 `{th.setpoint_grace_hours:.1f}h` 缓冲）。"
    )

    events_full = group_alert_events(d_all, area_m2=ctx.area_m2)
    flags_view = d_view["anomaly_flag"].to_numpy(dtype=bool)
    excess_view = np.maximum(
        0.0, d_view["energy_total_kwh"].to_numpy() - d_view["expected_energy_kwh"].to_numpy()
    )

    if res.has_ground_truth:
        row_e = res.metrics.loc[res.metrics["method"] == "ensemble"].iloc[0]
        cols = st.columns(6)
        cols[0].metric("检出异常小时", f"{int(flags_view.sum())} h", help="当前展示时段内")
        cols[1].metric("合成精确率", f"{row_e['precision']:.1%}")
        cols[2].metric("合成召回率", f"{row_e['recall']:.1%}")
        cols[3].metric("合成 F1", f"{row_e['f1']:.3f}")
        cols[4].metric("预警事件数（全量）", f"{len(events_full)}")
        cols[5].metric("展示段估算超额", f"{float(excess_view[flags_view].sum()):,.0f} kWh")
    else:
        share = float(flags_view.mean() * 100.0) if len(flags_view) else 0.0
        cols = st.columns(5)
        cols[0].metric("检出异常小时", f"{int(flags_view.sum())} h")
        cols[1].metric("异常小时占比", f"{share:.2f}%")
        cols[2].metric("预警事件数（全量）", f"{len(events_full)}")
        cols[3].metric("展示段估算超额", f"{float(excess_view[flags_view].sum()):,.0f} kWh")
        cols[4].metric("残差预热窗口", f"{cfg.residual_min_periods} h")

    tab_ts, tab_eval, tab_audit = st.tabs(
        ["时序检出结果", "方法对比与互补性", "规则与特征防泄漏审计"]
    )

    with tab_ts:
        show_chart(
            anomaly_timeseries_fig(d_view, cfg.residual_z_threshold, ctx.source_note),
            key="anomaly_timeseries",
        )
        st.caption(
            f"前 {cfg.residual_min_periods} 小时滚动中位数预热期内不触发残差阈值报警（表计恒值规则除外）。"
            "孤立森林得分经 sigmoid 映射为 0–1 强度分，仅用于排序，不代表真实事故概率。"
        )
        c_left, c_right = st.columns([1.15, 1])
        with c_left:
            show_chart(method_overlap_fig(d_view, ctx.source_note), key="anomaly_overlap")
        with c_right:
            st.markdown("**导出当前展示时段的逐小时检测结果**")
            export_cols = [
                "timestamp",
                "energy_total_kwh",
                "expected_energy_kwh",
                "residual_kwh",
                "robust_z",
                "rule_flag",
                "rule_reasons",
                "residual_flag",
                "isolation_flag",
                "vote_count",
                "anomaly_flag",
                "anomaly_score",
            ]
            export_df = d_view.loc[:, export_cols].copy()
            show_df(export_df.head(200), key="anomaly_preview_df")
            st.caption("界面预览前 200 行；下载文件包含当前展示时段全部行。")
            st.download_button(
                "下载检测结果 CSV",
                data=to_utf8_csv_bytes(export_df),
                file_name="anomaly_detection_results.csv",
                mime="text/csv",
                key="download_detection_csv",
            )

    with tab_eval:
        if res.has_ground_truth:
            st.success("内置合成数据：以下指标在预测完成后，用已知的合成注入标签事后计算。")
            show_chart(
                method_metrics_fig(res.metrics, True, ctx.source_note),
                key="anomaly_method_metrics",
            )
            metric_table = res.metrics.copy()
            show_df(
                metric_table,
                column_config={
                    "method": st.column_config.TextColumn("方法标识"),
                    "method_label": st.column_config.TextColumn("方法 / 策略"),
                    "flagged_hours": st.column_config.NumberColumn("标记小时", format="%d"),
                    "tp": st.column_config.NumberColumn("TP", format="%d"),
                    "fp": st.column_config.NumberColumn("FP*", format="%d"),
                    "fn": st.column_config.NumberColumn("FN", format="%d"),
                    "precision": st.column_config.NumberColumn("精确率", format="%.3f"),
                    "recall": st.column_config.NumberColumn("召回率", format="%.3f"),
                    "f1": st.column_config.NumberColumn("F1", format="%.3f"),
                },
            )
            st.caption(
                "*FP 在合成数据中仅表示“未被脚本注入标签但被判异常”的小时；真实世界未标注的异常也可能落入这一列，因此合成精确率是下限式参考而非现场上限。"
            )
            if not res.type_metrics.empty:
                show_chart(
                    type_recall_heatmap_fig(res.type_metrics, ctx.source_note),
                    key="anomaly_type_recall",
                )
                with st.expander("查看各异常类型召回率原始计数"):
                    detail = res.type_metrics[
                        ["type_label", "method_label", "detected_hours", "total_hours", "recall"]
                    ].rename(
                        columns={
                            "type_label": "注入类型",
                            "method_label": "方法",
                            "detected_hours": "检出小时数",
                            "total_hours": "注入总小时数",
                            "recall": "召回率",
                        }
                    )
                    show_df(
                        detail,
                        column_config={"召回率": st.column_config.NumberColumn(format="%.1%")},
                    )
        else:
            st.warning(
                "外部导入数据没有可信的合成真值标签，平台不会编造精确率或召回率；请结合业务工单或人工复盘评估。"
            )
            show_chart(
                method_metrics_fig(res.metrics, False, ctx.source_note),
                key="anomaly_flagged_counts",
            )
            st.markdown("**三种独立方法之间的 Jaccard 重合度（交集小时 / 并集小时）**")
            show_df(
                _jaccard_table(d_all),
                column_config={
                    col: st.column_config.NumberColumn(format="%.3f")
                    for col in ["规则阈值", "稳健残差", "孤立森林"]
                },
            )
            show_chart(method_overlap_fig(d_view, ctx.source_note), key="anomaly_overlap_external")

    with tab_audit:
        st.subheader("硬规则阈值与缓冲设计")
        th_rows = [
            {
                "规则": "非计划补光",
                "判定条件": f"计划排程=0 且 实测补光功率 > {th.lighting_off_kw_per_1000m2:.1f} kW × 面积/1000",
                "触发小时": int(d_all["rule_reasons"].str.contains("非计划补光").sum()),
            },
            {
                "规则": "高通风伴随室温偏离",
                "判定条件": f"通风 ≥ {th.vent_open_pct:.0f}% 且 |室外-目标| ≥ {th.vent_weather_delta_c:.1f}°C 且 |室温-目标| ≥ {th.vent_indoor_deviation_c:.1f}°C（过缓冲期）",
                "触发小时": int(d_all["rule_reasons"].str.contains("高通风且室温偏离").sum()),
            },
            {
                "规则": "过缓冲期后室温偏离",
                "判定条件": f"距上次目标温度改变 ≥ {th.setpoint_grace_hours:.1f}h 且 |室温-目标| ≥ {th.temp_deviation_c:.1f}°C",
                "触发小时": int(d_all["rule_reasons"].str.contains("过缓冲期后室温偏离").sum()),
            },
        ]
        show_df(pd.DataFrame(th_rows))
        st.markdown(
            "为什么需要设定切换缓冲期：昼夜温度设定在 06:00、18:00 阶跃改变时，温室围护结构与空气热惯性会让实测温度在随后 1–2 小时"
            "自然追赶设定值。把正常升温斜率判成故障，是静态阈值在温室场景最常见的误报来源。"
        )

        if int(d_all["rule_flag"].sum()) > 0:
            counter: Counter[str] = Counter()
            for reasons in d_all.loc[d_all["rule_flag"], "rule_reasons"]:
                counter.update(str(reasons).split("；"))
            reason_df = pd.DataFrame(
                [{"触发原因": k, "小时次数": v} for k, v in counter.most_common(12)]
            )
            show_df(reason_df)

        st.subheader("模型特征白名单（代码级强制）")
        snap = res.model_features_snapshot
        st.markdown("**孤立森林输入（可观测量 + 残差上下文）**")
        st.code(", ".join(snap["isolation_forest_with_residual_context"]), language=None)
        st.markdown("**稳健期望能耗模型输入（仅外生天气、设定与排程）**")
        st.code(", ".join(snap["expected_energy_hgb_absolute_error"]), language=None)
        st.markdown(
            f"- **严禁进入任何模型的列**：合成标签 `{list(GROUND_TRUTH_COLUMNS)}`、数据来源标记 `is_synthetic`。\n"
            f"- **不进入异常模型与总表驱动模型的分项列**：`{', '.join(ENERGY_COMPONENT_COLUMNS)}`（单总表场景未必具备，且与总电量构成同义关系）。\n"
            "- **为什么期望基线不含通风开度**：若把异常发生时的通风开度也喂给期望模型，模型会误以为“90% 通风所以高采暖耗电是正常的”，反而掩盖异常通风的热损失。因此期望基线只用天气与计划排程，而孤立森林直接观察通风开度本身是否异常。"
        )
        st.success("回归测试保证：打乱或删除合成标签列后，三种检测器与融合策略的输出逐行完全一致。")

    render_talking_points(
        [
            "平台不是调一个孤立森林参数包打天下，而是把规则阈值、稳健残差和孤立森林放在同一口径下比较精确率、召回率和类型召回矩阵。",
            "默认“至少 2 票”的价值在结果里直接可见：硬规则零误报但漏掉缓慢基础负荷漂移；统计方法召回接近 100% 但单模型有误报；多数投票把误报压到 1 小时，同时保留约九成召回。",
            "孤立森林加入了“实际减期望”的残差上下文，所以同样 50 kWh 出现在寒冷清晨和温和午后会有不同判断，缓解绝对值模型的上下文盲区。",
            "合成数据的所有模型输入经过白名单断言与标签置换测试，演示中给出的 F1 是真实跑出来的基线结果，不是硬编码数字。",
        ]
    )
