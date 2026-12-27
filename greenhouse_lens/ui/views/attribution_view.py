"""02 Energy attribution page."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from greenhouse_lens.analytics.attribution import build_decomposition_waterfall
from greenhouse_lens.analytics.kpis import end_use_summary
from greenhouse_lens.analytics.weather_normalization import (
    DegreeDaySpec,
    make_synthetic_stress_case,
    run_weather_normalization,
    split_periods_by_fraction,
)
from greenhouse_lens.config import FEATURE_LABELS, FEATURE_UNITS
from greenhouse_lens.data.schema import has_energy_breakdown
from greenhouse_lens.reporting import to_csv_bytes, to_excel_bytes
from greenhouse_lens.ui.common import (
    render_info_card,
    render_talking_points,
    show_chart,
    show_df,
)
from greenhouse_lens.ui.context import AppContext
from greenhouse_lens.viz.charts import (
    actual_vs_predicted_fig,
    attribution_waterfall_fig,
    end_use_area_fig,
    permutation_importance_fig,
)


def _weather_norm_bridge_fig(summary: dict, case_title: str = "") -> go.Figure:
    """构造朴素节能 vs 归一化节能 vs 气象桥余项的 Plotly 分组柱状图（kWh/天）。"""
    fig = go.Figure()
    fig.add_bar(
        x=["朴素节能", "气象桥余项", "气象归一化节能"],
        y=[
            float(summary["saving_naive_kwh_per_day"]),
            float(summary["weather_saving_kwh_per_day"]),
            float(summary["saving_norm_kwh_per_day"]),
        ],
        marker_color=["#EA580C", "#60A5FA", "#15803D"],
        text=[
            f"{summary['saving_naive_kwh_per_day']:+.2f}",
            f"{summary['weather_saving_kwh_per_day']:+.2f}",
            f"{summary['saving_norm_kwh_per_day']:+.2f}",
        ],
        textposition="outside",
        name="日均节能（kWh/天）",
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color="#64748B")
    title = (
        f"{case_title}：日均节能对账桥（正=省电，合成对照实验）"
        if case_title
        else "日均节能对账桥：朴素节能 = 气象归一化节能 + 气象桥余项（kWh/天）"
    )
    fig.update_layout(
        template="plotly_white",
        height=400,
        title=title,
        yaxis_title="日均节能量（kWh/天）",
        showlegend=False,
        margin=dict(l=50, r=30, t=70, b=40),
    )
    return fig


def _render_weather_normalization_section(ctx: AppContext) -> None:
    """渲染 HDD/CDD 气象归一化基线与节能归因区块（核心计算在 analytics/weather_normalization）。"""
    st.divider()
    st.subheader("B. 气象归一化与节能归因（HDD/CDD 度日模型）")
    st.caption(
        f"数据口径：{ctx.source_note}。基线模型只在基线期 A 拟合，再重放到报告期 B 的气象，"
        "把冷暖天气变化带来的“被动省电/增耗”与真实效率/运行变化剥离；结果为统计相关模型测算，非现场节能承诺。"
    )

    c_p1, c_p2, c_p3 = st.columns(3)
    with c_p1:
        heat_base = st.number_input(
            "气象归一化采暖平衡温度（°C）",
            min_value=-10.0,
            max_value=30.0,
            value=18.0,
            step=0.5,
            key="wn_heat_base",
        )
    with c_p2:
        cool_base = st.number_input(
            "气象归一化制冷平衡温度（°C）",
            min_value=5.0,
            max_value=45.0,
            value=24.0,
            step=0.5,
            key="wn_cool_base",
        )
    with c_p3:
        sched_flag = st.checkbox(
            "气象归一化加入小时与周末排程控制", value=True, key="wn_sched_ctrl"
        )

    mode = st.radio(
        "气象归一化数据来源模式",
        options=["当前展示时段前后对比", "内置合成注入压力实验（已知真实节能率）"],
        horizontal=True,
        key="wn_mode",
    )
    if heat_base >= cool_base:
        st.error("采暖平衡温度必须严格低于制冷平衡温度，否则 HDD 与 CDD 同小时重叠。")
        return

    spec = DegreeDaySpec(
        heating_base_c=float(heat_base),
        cooling_base_c=float(cool_base),
        add_schedule_controls=bool(sched_flag),
        min_rows=72,
    )

    if mode == "当前展示时段前后对比":
        frac = st.slider(
            "气象归一化基线期时间占比",
            min_value=0.30,
            max_value=0.70,
            value=0.50,
            step=0.05,
            key="wn_frac",
        )
        try:
            df_a, df_b = split_periods_by_fraction(
                ctx.display_df, train_fraction=float(frac), spec=spec
            )
            res = run_weather_normalization(df_a, df_b, spec)
        except ValueError as exc:
            st.info(
                f"当前筛选时段暂不足以做气象归一化对比（{exc}）。请放宽侧边栏展示日期范围，或切换上方压力实验模式。"
            )
            return
        s = res["summary"]
        mcols = st.columns(4)
        mcols[0].metric("气象归一化 · 朴素节能率", f"{s['saving_naive_pct']:+.2f}%")
        mcols[1].metric(
            "气象归一化 · 工程归一化节能率",
            f"{s['saving_norm_pct']:+.2f}%",
            help="分母为报告期气象下基线模型重放日均能耗，分子分母同工况",
        )
        mcols[2].metric("气象归一化 · 气象桥贡献", f"{s['weather_saving_kwh_per_day']:+.2f} kWh/d")
        mcols[3].metric("气象归一化 · 基线模型 R²", f"{s['r2_train']:.4f}")
        st.caption(
            f"基线期日均 {s['base_meas_kwh_per_day']:.2f} kWh/d（均温 {s['mean_temp_base_c']:.2f}°C），"
            f"报告期日均 {s['post_meas_kwh_per_day']:.2f} kWh/d（均温 {s['mean_temp_post_c']:.2f}°C）；"
            f"报告期气象下基线应有日均 {s['base_replay_at_post_weather_kwh_per_day']:.2f} kWh/d。"
            f"采暖斜率 {s['hdd_beta_kwh_per_deg_h']:+.4f}、制冷斜率 {s['cdd_beta_kwh_per_deg_h']:+.4f} kWh/°C；"
            f"报告期温度超出基线包络占比 {s['temp_extrapolation_post_share_pct']:.2f}%；桥残差 {s['bridge_residual_kwh_per_day']:.1e} kWh/d。"
        )
        if s["warnings"]:
            for w in s["warnings"]:
                st.warning(f"模型诊断提示：{w}")
        show_chart(_weather_norm_bridge_fig(s), key="wn_bridge_chart_real")

        tbl = pd.DataFrame(
            [
                {"指标": "基线期实测日均(kWh/d)", "数值": s["base_meas_kwh_per_day"]},
                {"指标": "报告期实测日均(kWh/d)", "数值": s["post_meas_kwh_per_day"]},
                {
                    "指标": "报告期气象基线重放日均(kWh/d)",
                    "数值": s["base_replay_at_post_weather_kwh_per_day"],
                },
                {"指标": "朴素节能量(kWh/d)", "数值": s["saving_naive_kwh_per_day"]},
                {"指标": "气象归一化节能量(kWh/d)", "数值": s["saving_norm_kwh_per_day"]},
                {"指标": "气象桥余项(kWh/d)", "数值": s["weather_saving_kwh_per_day"]},
                {"指标": "同分母(A期)归一化节能率(%)", "数值": s["saving_norm_pct_on_base_a"]},
                {"指标": "同分母气象桥贡献率(%)", "数值": s["weather_saving_pct_of_base_a"]},
            ]
        )
        show_df(tbl, column_config={"数值": st.column_config.NumberColumn(format="%.4f")})
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "下载气象归一化摘要 CSV",
                data=to_csv_bytes(tbl),
                file_name="weather_normalization_summary.csv",
                mime="text/csv",
                key="wn_dl_csv",
            )
        with d2:
            coef_df = pd.DataFrame(
                {"特征": list(res["model"].feature_names), "回归系数": list(res["model"].beta)}
            )
            st.download_button(
                "下载气象归一化参数与系数 Excel",
                data=to_excel_bytes({"归一化摘要": tbl, "模型系数": coef_df}),
                file_name="weather_normalization_detail.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="wn_dl_xlsx",
            )
    else:
        cases = [
            ("no_saving_warm_winter", "无节能·暖冬假象（η=0%，偏暖+4°C）"),
            ("real_saving_cold_spell", "真节能15%·寒潮掩盖（η=15%，偏冷−4°C）"),
            ("real_saving_warm_spell", "真节能10%·暖冬高估（η=10%，偏暖+4°C）"),
        ]
        c_map = dict(cases)
        case_key = st.selectbox(
            "气象归一化压力实验场景选择",
            options=[k for k, _ in cases],
            format_func=lambda k: c_map[k],
            key="wn_case_key",
        )
        sa, sb, meta = make_synthetic_stress_case(case_key, seed=42)
        s = run_weather_normalization(sa, sb, spec)["summary"]
        st.caption(
            f"合成压力测试数据 · 非实测｜显式注入真实节能率 η_true = {meta['eta_true'] * 100:.1f}%，温度平移 {meta['temp_shift_c']:+.1f}°C。"
        )
        mcols = st.columns(4)
        mcols[0].metric("气象归一化 · 注入真值 η", f"{meta['eta_true'] * 100:.2f}%")
        mcols[1].metric("气象归一化 · 朴素节能率", f"{s['saving_naive_pct']:+.2f}%")
        mcols[2].metric("气象归一化 · 恢复节能率", f"{s['saving_norm_pct']:+.2f}%")
        mcols[3].metric(
            "气象归一化 · 恢复偏差", f"{s['saving_norm_pct'] - meta['eta_true'] * 100:+.2f} pp"
        )

        comp_fig = go.Figure()
        comp_fig.add_bar(
            x=["注入真值", "朴素未归一化", "气象归一化"],
            y=[meta["eta_true"] * 100.0, s["saving_naive_pct"], s["saving_norm_pct"]],
            marker_color=["#334155", "#EA580C", "#15803D"],
            text=[
                f"{meta['eta_true'] * 100:.2f}%",
                f"{s['saving_naive_pct']:.2f}%",
                f"{s['saving_norm_pct']:.2f}%",
            ],
            textposition="outside",
        )
        comp_fig.update_layout(
            template="plotly_white",
            height=380,
            title="注入真值 vs 朴素节能率 vs 气象归一化节能率（%）",
            yaxis_title="节能率（%）",
            margin=dict(l=50, r=30, t=70, b=40),
        )
        show_chart(comp_fig, key="wn_stress_bar_chart")
        st.caption(
            f"kWh/d 对账：朴素 {s['saving_naive_kwh_per_day']:+.2f} = 归一化 {s['saving_norm_kwh_per_day']:+.2f} "
            f"+ 气象桥余项 {s['weather_saving_kwh_per_day']:+.2f}（残差 {s['bridge_residual_kwh_per_day']:.1e}）"
        )
        exp_df = pd.DataFrame(
            [
                {
                    "场景": meta["label"],
                    "注入真实节能率%": meta["eta_true"] * 100.0,
                    "朴素节能率%": s["saving_naive_pct"],
                    "气象归一化节能率%": s["saving_norm_pct"],
                },
            ]
        )
        st.download_button(
            "下载压力实验对照结果 CSV",
            data=to_csv_bytes(exp_df),
            file_name="weather_normalization_stress_case.csv",
            mime="text/csv",
            key="wn_dl_stress_csv",
        )

    render_talking_points(
        [
            "核心结论：‘冬天变暖时未做任何改造也会省电，寒潮来袭时做了 15% 节能也可能看起来电费没降；我们用基线期单独拟合度日模型再重放到报告期气象，把天气功劳从节能里剥离。’",
            "为什么不用全量数据拟合再对比：若把报告期放进回归，改造后的真实节能会被拟合进截距，导致模型‘看不见’节能效果。",
            "口径严谨点：工程归一化节能率的分子（节能量）与分母（基线能耗）必须同处报告期气象工况；另提供同 A 期分母的百分比桥用于严格相加对账。",
        ]
    )


def render(ctx: AppContext) -> None:
    st.header("02 能耗归因")
    st.caption(
        "把“电耗由哪些分项构成”与“哪些外部条件推动了模型预测”分开回答；前者是能量核算，后者是统计模型分解。"
    )

    c1, c2 = st.columns(2)
    with c1:
        render_info_card(
            "A. 分项计量归因（会计恒等式）",
            "总电量 = 采暖 + 制冷 + 补光 + 通风风机 + 灌溉泵 + 其他。能量加总严格闭合，但依赖各支路独立电表。",
        )
    with c2:
        render_info_card(
            "B. 驱动因素归因（Ridge 加性模型）",
            "用外生天气、设定值、计划排程与周期项拟合总电量，计算相对参考工况的线性贡献。属于相关性分解，不等于严格因果。",
        )

    st.subheader("A. 分项计量构成")
    if not has_energy_breakdown(ctx.display_df):
        st.info(
            "当前数据未整组提供 6 个分项能耗列（或分项已判为不可用），已自动隐藏构成核算，仅展示下方的驱动因素模型归因。"
        )
    else:
        daily = st.toggle(
            "按日汇总显示（关闭则为逐小时堆叠面积）", value=True, key="attr_daily_toggle"
        )
        show_chart(
            end_use_area_fig(ctx.display_df, daily, ctx.source_note), key="attr_end_use_area"
        )
        summary = end_use_summary(ctx.display_df)
        if summary is not None:
            display_summary = summary.rename(
                columns={
                    "label": "分项",
                    "total_kwh": "累计电量 (kWh)",
                    "share_pct": "占比 (%)",
                    "mean_kwh": "小时均值 (kWh)",
                    "peak_kwh": "小时峰值 (kWh)",
                    "corr_outdoor_temp": "与室外温度 Pearson r",
                }
            )[
                [
                    "分项",
                    "累计电量 (kWh)",
                    "占比 (%)",
                    "小时均值 (kWh)",
                    "小时峰值 (kWh)",
                    "与室外温度 Pearson r",
                ]
            ]
            show_df(
                display_summary,
                column_config={
                    "累计电量 (kWh)": st.column_config.NumberColumn(format="%.1f"),
                    "占比 (%)": st.column_config.NumberColumn(format="%.2f"),
                    "小时均值 (kWh)": st.column_config.NumberColumn(format="%.2f"),
                    "小时峰值 (kWh)": st.column_config.NumberColumn(format="%.2f"),
                    "与室外温度 Pearson r": st.column_config.NumberColumn(format="%.3f"),
                },
            )
            st.caption(
                "相关系数仅描述线性同变方向；例如采暖耗电与室外温度通常呈负相关，补光若由固定排程驱动则与即时室温相关性较弱。"
            )

    _render_weather_normalization_section(ctx)

    st.divider()
    st.subheader("C. 驱动因素模型归因（Ridge 相关性分解）")
    att = ctx.attribution
    if att is None:
        st.warning(
            "归因模型至少需要 96 行小时数据（4 天）才能进行时间切分评估；当前数据不足，其余监控与预警页面不受影响。"
        )
        return

    m = att.metrics
    cols = st.columns(5)
    cols[0].metric("时间留出测试 R²", f"{float(m['test_r2']):.3f}")
    cols[1].metric("时间留出 MAE", f"{float(m['test_mae_kwh']):.2f} kWh")
    cols[2].metric("训练内 5 折时序 CV MAE", f"{float(m['cv_mae_mean_kwh']):.2f} kWh")
    cols[3].metric("训练 / 测试小时数", f"{m['train_rows']} / {m['test_rows']}")
    cols[4].metric("全量重拟合残差 MAE", f"{float(m['full_fit_residual_mae_kwh']):.2f} kWh")
    st.caption(
        f"时间切分方式：按时间顺序前 80% 训练、后 20%（自 {str(m['test_start'])[:16]} 起）做完全未见测试；"
        "置换重要性只用该留出模型计算。下面的瀑布图与情景推演使用评估完成后在全量数据上重拟合的模型。"
    )

    full_df = ctx.full_detection_df
    display_df = ctx.display_df
    mode = st.radio(
        "分解粒度", ["单小时", "指定日期全天均值"], horizontal=True, key="attr_granularity"
    )
    if mode == "单小时":
        options = pd.to_datetime(display_df["timestamp"]).sort_values().tolist()
        peak_ts = pd.Timestamp(display_df.loc[display_df["energy_total_kwh"].idxmax(), "timestamp"])
        default_idx = options.index(peak_ts) if peak_ts in options else 0
        chosen_ts = st.selectbox(
            "选择要解释的整点时刻",
            options,
            index=default_idx,
            format_func=lambda t: pd.Timestamp(t).strftime("%Y-%m-%d %H:00"),
            key="attr_hour_choice",
        )
        pos_array = np.flatnonzero(full_df["timestamp"] == pd.Timestamp(chosen_ts).to_numpy())
        scope_label = pd.Timestamp(chosen_ts).strftime("%Y-%m-%d %H:00")
    else:
        dates = sorted(pd.to_datetime(display_df["date"]).unique().tolist())
        chosen_date = st.selectbox(
            "选择日期",
            dates,
            format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"),
            key="attr_date_choice",
        )
        pos_array = np.flatnonzero(full_df["date"] == pd.Timestamp(chosen_date))
        scope_label = pd.Timestamp(chosen_date).strftime("%Y-%m-%d") + " 全天"

    if len(pos_array) == 0:
        st.info("所选位置无有效样本。")
        return

    waterfall_df, summary = build_decomposition_waterfall(att, full_df, pos_array.tolist())
    st.markdown(f"**当前解释对象：{scope_label}（{summary['sample_hours']} 个小时样本）**")
    st.caption(
        f"闭合校验：基准参考点预测 {summary['reference_prediction_kwh']:.2f} + 各组驱动净贡献 "
        f"{summary['driver_net_effect_kwh']:+.2f} = 模型预测 {summary['model_prediction_kwh']:.2f}；"
        f"模型预测 {summary['model_prediction_kwh']:.2f} + 未解释残差 {summary['residual_mean_kwh']:+.2f} "
        f"= 实际观测 {summary['actual_mean_kwh']:.2f} kWh。未解释残差被单独亮出，绝不硬塞给某个驱动因素。"
    )
    show_chart(attribution_waterfall_fig(waterfall_df, ctx.source_note), key="attr_waterfall")

    left, right = st.columns(2)
    with left:
        show_chart(
            permutation_importance_fig(att.permutation_importance, ctx.source_note),
            key="attr_perm_importance",
        )
    with right:
        st.markdown("**原始量纲回归系数（全量重拟合模型）**")
        coef_table = pd.DataFrame(
            {
                "特征": [FEATURE_LABELS[f] for f in att.feature_names],
                "单位": [FEATURE_UNITS[f] for f in att.feature_names],
                "系数 (kWh/单位)": att.raw_coefficients.to_numpy(),
                "参考中位数": [float(att.reference_values[f]) for f in att.feature_names],
            }
        )
        show_df(
            coef_table,
            column_config={
                "系数 (kWh/单位)": st.column_config.NumberColumn(format="%.4f"),
                "参考中位数": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        st.caption(
            "通风开度与温度、补光排程与时刻之间存在共线性，单个系数会在相关变量间分摊；"
            "因此同时提供保持组内结构不变的组别置换重要性作为互补核对。"
        )

    with st.expander("查看残差诊断、特征边界与方法说明"):
        show_chart(
            actual_vs_predicted_fig(full_df, att.predictions, ctx.source_note),
            key="attr_resid_diag",
        )
        st.markdown(
            "- **纳入模型的特征**：采暖/制冷度时（由室外温度计算）、太阳辐射、风速、目标温度设定、通风运行状态、计划补光排程标志、日内正余弦周期项。\n"
            "- **刻意排除的特征**：室内温度（它是能耗与控制的结果，纳入会引入反向因果捷径）、6 个分项电耗（直接由总表加总构成，属于同义反复）、合成真值标签。\n"
            "- **为什么日内正余弦项叫“未观测作息代理”**：温室人员管理、设备启停等作息常固定在特定时刻发生，但模型看不到具体生产日志，只能用正余弦项近似这部分日内节律。"
        )

    render_talking_points(
        [
            "先区分两类归因：分项电耗相加得到总电耗是会计恒等式；驱动因素回归解释的是统计预测中各因素的相对贡献，二者不能混为一谈。",
            "评估严格按时间先后切分，避免把未来天气信息随机泄漏到训练集；报告的主指标来自最后 20% 未见时段，图表分解才使用全量重拟合模型。",
            "瀑布图强制加入“未解释残差”一栏，使 基准 + 驱动贡献 + 残差 = 实际观测 精确闭合，这比把所有差额都归因给天气更诚实。",
            "模型刻意排除室内温度和分项电耗：室内温度是能耗和调控共同作用的结果，分项电耗本身就是总电耗的组成部分，把它们放进总电耗归因会制造虚假解释力。",
        ]
    )
