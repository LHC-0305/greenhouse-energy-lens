"""06 因果与漂移诊断视图：DML 偏效应去偏验证 + 在线保形/CUSUM 持续效率漂移实验台。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from greenhouse_lens.analytics.causal_drift import (
    run_dml_confounding_benchmark,
    run_online_conformal_and_drift_benchmark,
)
from greenhouse_lens.config import SYNTHETIC_BADGE
from greenhouse_lens.reporting import to_csv_bytes, to_excel_bytes
from greenhouse_lens.ui.common import (
    render_info_card,
    render_talking_points,
    show_chart,
    show_df,
)
from greenhouse_lens.ui.context import AppContext

ROOT = Path(__file__).resolve().parents[3]
SNAPSHOT_JSON = ROOT / "docs" / "causal_dml_deepening_results.json"


@st.cache_data(show_spinner=False)
def _load_committed_snapshot(path_str: str, mtime_ns: int) -> dict[str, Any]:
    """读取仓库提交态 docs/causal_dml_deepening_results.json（与 README 第 11 节完全同源），mtime 变化时自动失效缓存。"""
    _ = mtime_ns
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def _run_live_dml_cached(
    n_replications: int,
    theta_true: float,
    embargo: int,
) -> dict[str, Any]:
    """按用户在界面指定的参数实时重跑 DML Monte Carlo（仅传入三个纯数值参数，缓存安全可复算）。"""
    res = run_dml_confounding_benchmark(
        n_replications=int(n_replications),
        days=90,
        theta_true=float(theta_true),
        embargo=int(embargo),
        weather_seed=42,
        max_iter=120,
    )
    return {
        "summary": res["summary"],
        "estimator_table": res["estimator_table"],
        "placebo_table": res["placebo_table"],
        "replications_table": res["replications_table"],
    }


@st.cache_data(show_spinner=False)
def _run_live_drift_cached(
    alpha: float, target_shift_sigma: float, h_cusum: float
) -> dict[str, Any]:
    """按界面选定的 α、目标漂移 σ 倍数与 CUSUM 阈值 h 实时运行纯净合成基线漂移实验（约 1 秒级）。"""
    res = run_online_conformal_and_drift_benchmark(
        days=75,
        alpha=float(alpha),
        window_h=336,
        target_shift_sigma=float(target_shift_sigma),
        h_cusum=float(h_cusum),
        seed=42,
    )
    return {
        "summary": res["summary"],
        "drift_table": res["drift_table"],
        "frontier_table": res["frontier_table"],
        "detail_curves": res["detail_curves"],
    }


def _snapshot_dml_bundle(doc: dict[str, Any]) -> dict[str, Any]:
    """把 JSON 中的 list[dict] 表格恢复为 DataFrame，与实时重算返回结构完全对齐。"""
    dml = doc["dml"]
    return {
        "summary": dml["summary"],
        "estimator_table": pd.DataFrame(dml["estimator_table"]),
        "placebo_table": pd.DataFrame(dml["placebo_table"]),
        "replications_table": pd.DataFrame(dml["replications_table"]),
    }


def _dml_mean_fig(est_df: pd.DataFrame, theta_true: float) -> go.Figure:
    """Plotly 横向对比三种估计器 MC 平均 θ 与 ±1.96 HAC 标准误误差棒。"""
    fig = go.Figure()
    colors = ["#c0392b", "#e67e22", "#1e8449"]
    for i, row in est_df.reset_index(drop=True).iterrows():
        fig.add_trace(
            go.Bar(
                x=[str(row["估计方法"])],
                y=[float(row["MC平均θ"])],
                marker_color=colors[i % len(colors)],
                width=0.5,
                name=str(row["估计方法"]),
                legendgroup=f"g{i}",
                showlegend=False,
                error_y=dict(
                    type="data",
                    array=[1.96 * float(row["平均HAC标准误"])],
                    visible=True,
                    color="#1f2937",
                ),
                customdata=[
                    [
                        float(row["MC偏差(均值−真值)"]),
                        float(row["MC_RMSE"]),
                        float(row["95%CI经验覆盖率"]),
                    ]
                ],
                hovertemplate=(
                    "%{x}<br>MC平均θ=%{y:.4f}<br>MC偏差=%{customdata[0]:+.4f}"
                    "<br>RMSE=%{customdata[1]:.4f}<br>95%CI覆盖率=%{customdata[2]:.2%}<extra></extra>"
                ),
            )
        )
    fig.add_hline(
        y=float(theta_true),
        line_dash="dash",
        line_color="#0b5394",
        line_width=2,
        annotation_text=f"真实 θ_true = {theta_true:.2f}",
        annotation_position="top left",
    )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#6b7280")
    fig.update_layout(
        title="三种估计器的 MC 平均偏效应（误差棒为 ±1.96 × 平均 HAC 标准误）",
        yaxis_title="θ（kWh / 每百分点通风开度上调）",
        height=430,
        template="plotly_white",
        showlegend=False,
    )
    return fig


def _drift_dual_panel_fig(drift_bundle: dict[str, Any]) -> go.Figure:
    """Plotly 双面板交互图：上图残差与保形阈值吸收，下图 Page CUSUM 积分累积。"""
    dc = drift_bundle["detail_curves"]
    hrs_day = [v / 24.0 for v in dc["hours_relative_to_drift_start"]]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        subplot_titles=(
            "A. 残差与保形阈值：在线保形把持续能耗上浮逐步吸收进新阈值",
            "B. 固定参考 Page CUSUM：把微弱持续偏移积少成多越过决策阈值 h",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=hrs_day,
            y=dc["residual_kwh"],
            mode="lines",
            line=dict(color="#9ca3af", width=1),
            name="基线残差 r_t",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hrs_day,
            y=dc["online_conformal_threshold_kwh"],
            mode="lines",
            line=dict(color="#e67e22", width=2.2),
            name="在线滚动保形上限（336h 滑窗）",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hrs_day,
            y=dc["static_conformal_threshold_kwh"],
            mode="lines",
            line=dict(color="#8e44ad", width=2, dash="dash"),
            name="静态保形固定阈值",
        ),
        row=1,
        col=1,
    )
    s = drift_bundle["summary"]
    fig.add_trace(
        go.Scatter(
            x=hrs_day,
            y=dc["cusum_value"],
            mode="lines",
            line=dict(color="#1e8449", width=2),
            name="Page CUSUM C_t",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hrs_day,
            y=dc["cusum_h_line"],
            mode="lines",
            line=dict(color="#c0392b", width=2, dash="dash"),
            name=f"CUSUM 阈值 h={float(s['h_cusum']):.1f}",
        ),
        row=2,
        col=1,
    )
    fig.add_vrect(
        x0=14.0, x1=17.0, fillcolor="#d5f5e3", opacity=0.45, line_width=0, row="all", col=1
    )
    for r in (1, 2):
        fig.add_vline(x=0.0, line_dash="dashdot", line_color="#c0392b", row=r, col=1)
    fig.update_xaxes(title_text="相对漂移注入起点的时间（天）", row=2, col=1)
    fig.update_yaxes(title_text="残差 / 阈值 (kWh)", row=1, col=1)
    fig.update_yaxes(title_text="CUSUM 统计量 C_t", row=2, col=1)
    fig.update_layout(
        height=680, template="plotly_white", legend=dict(orientation="h", y=1.12, x=0)
    )
    return fig


def _df_to_md_table(df: pd.DataFrame) -> str:
    """纯 Python 生成 Markdown 管道表（不依赖 pandas.to_markdown 的可选包 tabulate）。"""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in df.itertuples(index=False):
        cells: list[str] = []
        for v in row:
            if isinstance(v, float):
                txt = "—" if v != v else f"{v:.4f}".rstrip("0").rstrip(".")
            else:
                txt = str(v)
            cells.append(txt.replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _build_markdown_summary(
    dml_b: dict[str, Any], dr_b: dict[str, Any], dml_source_label: str
) -> bytes:
    """在内存中生成 Markdown 分析报告字节串，供下载按钮直接导出（绝不落盘到仓库）。"""
    s_d = dml_b["summary"]
    s_s = dr_b["summary"]
    lines = [
        "# 温室能耗因果去偏与持续效率漂移诊断报告（演示/合成数据）",
        "",
        f"> {SYNTHETIC_BADGE}。本报告由 Greenhouse Energy Lens 页面 06 导出，所有数字来自代码实时/快照计算。",
        "",
        "## 1. DML 因果偏效应验证（半合成基准）",
        f"- 数据来源口径：{dml_source_label}",
        f"- 设定真实偏效应 θ_true = {s_d['theta_true']:.2f} kWh/百分点，样本量 N = {s_d['n_hours']} h，Monte Carlo 重复 R = {s_d['n_replications']} 次（固定气象 X、仅变噪声）。",
        f"- 朴素 OLS：MC 平均 θ = {s_d['naive_mc_mean_theta']:.4f}（符号反转），MC 偏差 = {s_d['naive_mc_bias']:+.4f}。",
        f"- 线性控制 OLS：MC 平均 θ = {s_d['linear_mc_mean_theta']:.4f}，MC 偏差 = {s_d['linear_mc_bias']:+.4f}。",
        f"- DML：MC 平均 θ = {s_d['dml_mc_mean_theta']:.4f}，MC 偏差 = {s_d['dml_mc_bias']:+.4f}，较线性 OLS 绝对偏差降低 {s_d['dml_abs_bias_reduction_vs_linear_pct']:.2f}%，RMSE 降低 {s_d['dml_rmse_reduction_vs_linear_pct']:.2f}%。",
        "",
        "## 2. 在线保形与 Page CUSUM 持续效率漂移",
        f"- 纯净留出段（第 28–42 天）在线保形经验 FPR = {s_s['empirical_fpr_online_clean_heldout'] * 100:.2f}%（名义 α={s_s['alpha_nominal']:.2f}），静态保形 FPR = {s_s['empirical_fpr_static_clean_heldout'] * 100:.2f}%。",
        f"- 当前 CUSUM 参数：target_shift_sigma={s_s['target_shift_sigma_cusum']:.1f}（k_slack={s_s['k_slack_cusum']:.2f}），h={s_s['h_cusum']:.1f}；纯净段 14 天独立误报 {s_s['clean_cusum_independent_alarm_episodes_14d']} 次。",
        "",
        "### 逐漂移幅度结果",
        _df_to_md_table(dr_b["drift_table"]),
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def render(ctx: AppContext) -> None:
    """渲染第 6 页：因果双重机器学习去偏与持续效率漂移诊断实验台。

    为避免污染外部上传 CSV 无真值可核验的原则，本页所有因果效应数值与漂移检出延迟均在
    显式已知真值的半合成/纯净合成基准上计算；ctx 仅用于提示当前侧边栏数据源模式。
    """
    st.header("06 因果与漂移诊断")
    st.caption(
        "把“相关归因”升级为“因果去偏估计”，并回答“设备效率慢慢变差时，为什么自适应阈值会把故障当成新常态”。"
    )
    mode_hint = "内置合成数据" if ctx.source_kind == "synthetic" else "外部 CSV（无因果/漂移真值）"
    st.info(
        f"当前侧边栏数据源模式：{mode_hint}。为保证每个指标都有可核验真值（θ_true、漂移注入起点 t₀），"
        f"本页使用**显式设定真值的半合成因果基准**与**纯净合成温室 + 人工注入持续偏移**两类演示数据，"
        f"绝不在无真值的用户 CSV 上编造因果效应。"
    )

    # ---------------- Part A: DML 因果去偏 ----------------
    st.subheader("A. 因果去偏：朴素 OLS vs 线性控制 OLS vs 阻塞交叉拟合 DML")
    render_info_card(
        "为什么直接对观测电耗回归“开风机”会得到错误结论？",
        "操作员在暖天、强辐射天倾向于开更大通风（内生选择）。暖天同时意味着采暖负荷低，导致观测上“通风越大、电耗越低”——"
        "真实多开风机其实增加冷风渗透能耗（本基准设定 θ_true>0）。DML 通过非线性交叉拟合剥离 E[Y|X] 与 E[T|X]，"
        "用正交残差回归消除混杂，并用 Newey–West HAC（L=24h）给出抗自相关的标准误。",
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        theta_true = float(
            st.select_slider(
                "真实因果系数 θ_true（半合成设定）",
                options=[0.2, 0.3, 0.42, 0.5, 0.6],
                value=0.42,
                key="cd_theta_sel",
            )
        )
    with col2:
        n_reps = int(
            st.select_slider(
                "Monte Carlo 重复次数 R（固定气象变噪声）",
                options=[4, 8, 16],
                value=16,
                key="cd_reps_sel",
            )
        )
    with col3:
        embargo = int(
            st.select_slider(
                "跨折 embargo 隔离带（小时）", options=[12, 24, 48], value=24, key="cd_embargo_sel"
            )
        )

    use_snapshot = (
        abs(theta_true - 0.42) < 1e-12 and n_reps == 16 and embargo == 24 and SNAPSHOT_JSON.exists()
    )
    if use_snapshot:
        mtime_ns = SNAPSHOT_JSON.stat().st_mtime_ns
        dml_b = _snapshot_dml_bundle(_load_committed_snapshot(str(SNAPSHOT_JSON), mtime_ns))
        dml_source_label = "仓库提交态实测快照 docs/causal_dml_deepening_results.json（与 README 第 11 节同源；调整参数即触发实时重算）"
    else:
        with st.spinner("正在按新参数实时运行 DML 阻塞交叉拟合 Monte Carlo（约 5–30 秒）…"):
            dml_b = _run_live_dml_cached(
                n_replications=n_reps, theta_true=theta_true, embargo=embargo
            )
        dml_source_label = "界面当前参数实时计算结果（未写回仓库快照）"

    st.caption(f"数据口径：{SYNTHETIC_BADGE}｜当前数值来源：{dml_source_label}")
    s_d = dml_b["summary"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "DML MC平均θ", f"{s_d['dml_mc_mean_theta']:.4f}", delta=f"真值 {s_d['theta_true']:.2f}"
    )
    m2.metric(
        "DML MC偏差",
        f"{s_d['dml_mc_bias']:+.4f}",
        delta=f"绝对偏差降 {s_d['dml_abs_bias_reduction_vs_linear_pct']:.1f}% vs 线性OLS",
    )
    m3.metric(
        "朴素OLS MC平均θ",
        f"{s_d['naive_mc_mean_theta']:+.4f}",
        delta=f"偏差 {s_d['naive_mc_bias']:+.4f}（符号反转）",
        delta_color="inverse",
    )
    m4.metric(
        "DML MC RMSE",
        f"{s_d['dml_mc_rmse']:.4f}",
        delta=f"较线性OLS降 {s_d['dml_rmse_reduction_vs_linear_pct']:.1f}%",
    )

    show_chart(
        _dml_mean_fig(dml_b["estimator_table"], float(s_d["theta_true"])),
        key="cd_dml_mean_chart",
    )
    st.markdown("**安慰剂检验（对 T 做 1/2/3 周整周期循环移位，保留周相位但打断真实因果同步）**")
    show_df(dml_b["placebo_table"])
    with st.expander("展开查看完整去偏指标表与逐次 Monte Carlo 明细"):
        show_df(dml_b["estimator_table"])
        show_df(dml_b["replications_table"])

    # ---------------- Part B: 在线保形 vs CUSUM 持续漂移 ----------------
    st.subheader("B. 持续效率退化监测：在线滚动保形 vs 固定参考 Page CUSUM")
    render_info_card(
        "“把基线调自适应”为什么会漏掉慢性效率劣化？",
        "在线滚动保形用过去 14 天（336h）残差分位数定阈值，季节变化时它能保持名义虚警率；"
        "但当设备结垢/冷媒泄漏导致电耗持续上升 4%–8% 时，14 天后校准窗里全是漂移后的残差，阈值随之抬升，"
        "设备劣化就被当成“新常态”吸收掉。固定参考 Page CUSUM 锚定干净参考期 μ_ref，不重置基线。",
    )

    b1, b2, b3 = st.columns(3)
    with b1:
        alpha = float(
            st.select_slider(
                "名义显著性 α（保形单侧 FPR 目标）",
                options=[0.05, 0.1, 0.2],
                value=0.1,
                key="cd_alpha_sel",
            )
        )
    with b2:
        tsig = float(
            st.select_slider(
                "CUSUM 目标漂移量 target_shift_sigma",
                options=[0.6, 0.8, 1.0],
                value=0.8,
                key="cd_tsig_sel",
            )
        )
    with b3:
        h_cusum = float(
            st.select_slider(
                "CUSUM 决策阈值 h（越大越保守）",
                options=[5.0, 6.0, 6.5, 8.0],
                value=6.5,
                key="cd_h_sel",
            )
        )

    with st.spinner("正在计算纯净温室基线残差与各方法漂移轨迹…"):
        dr_b = _run_live_drift_cached(alpha=alpha, target_shift_sigma=tsig, h_cusum=h_cusum)
    s_s = dr_b["summary"]
    st.caption(
        f"数据口径：{SYNTHETIC_BADGE}（纯净物理仿真 + 第 42 天人工注入 4%/6%/8% 持续偏移，非田间实测）。"
    )

    b_m1, b_m2, b_m3, b_m4 = st.columns(4)
    b_m1.metric(
        "在线保形留出纯净FPR",
        f"{s_s['empirical_fpr_online_clean_heldout'] * 100:.2f}%",
        delta=f"名义 α={alpha * 100:.0f}%",
    )
    b_m2.metric(
        "单点3.5σ后30天报警小时",
        f"{int(s_s['rep_6pct_point_post_hits'])} h",
        delta="6%慢漂移完全漏检",
    )
    b_m3.metric(
        "在线保形后30天报警小时",
        f"{int(s_s['rep_6pct_online_conf_post_hits'])} h",
        delta=f"窗饱和后第15–17天仅 {int(s_s['rep_6pct_online_conf_saturated_hits_72h'])}/72 h",
        delta_color="off",
    )
    b_m4.metric(
        "固定参考CUSUM后30天报警",
        f"{int(s_s['rep_6pct_cusum_post_hits'])} h",
        delta=f"首达延迟 {s_s['rep_6pct_cusum_delay_h']} h",
    )

    st.plotly_chart(
        _drift_dual_panel_fig(dr_b), width="stretch", theme=None, key="cd_drift_panel_chart"
    )
    st.markdown("**四类方法在三种漂移幅度下的实测对比（前 14 天纯净段未调参）**")
    show_df(dr_b["drift_table"])
    with st.expander("展开查看 CUSUM (k, h) 误报—检出前沿表"):
        st.caption(
            "不隐藏误报代价：想压低纯净期误报次数，需要承担更高 h 带来的报警小时数下降与理论 ARL0 非线性拉长。"
        )
        show_df(dr_b["frontier_table"])

    st.markdown("**导出本次展示结果（全部内存序列化，不在仓库目录写入数据文件）**")
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "下载 DML 去偏汇总 CSV",
            data=to_csv_bytes(dml_b["estimator_table"]),
            file_name="dml_causal_debias_summary.csv",
            mime="text/csv",
            key="cd_dl_dml_csv",
        )
    with dl2:
        st.download_button(
            "下载漂移诊断明细 CSV",
            data=to_csv_bytes(dr_b["drift_table"]),
            file_name="drift_monitoring_comparison.csv",
            mime="text/csv",
            key="cd_dl_drift_csv",
        )
    with dl3:
        st.download_button(
            "下载因果与漂移完整 Excel 工作簿",
            data=to_excel_bytes(
                {
                    "DML估计器对比": dml_b["estimator_table"],
                    "安慰剂检验": dml_b["placebo_table"],
                    "漂移四法对比": dr_b["drift_table"],
                    "CUSUM参数前沿": dr_b["frontier_table"],
                }
            ),
            file_name="causal_and_drift_causal_dml_deepening_results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="cd_dl_excel",
        )
    st.download_button(
        "下载 Markdown 实验结论报告",
        data=_build_markdown_summary(dml_b, dr_b, dml_source_label),
        file_name="causal_drift_report.md",
        mime="text/markdown",
        key="cd_dl_md",
    )

    render_talking_points(
        [
            "因果基准明确写出 θ_true=0.42 与内生选择方程，避免把观测相关性包装成因果：朴素 OLS 因暖天少采暖的共因效应把正向耗能估成负值（符号反转）。",
            "DML 的关键不是“用了机器学习”，而是 Neyman 正交化得分 + 折外预测（cross-fitting）+ 时间块 embargo 隔离 + 小时级 HAC 标准误四件事同时做对。",
            "诚实披露局限：R=16 时覆盖率步长 1/16；HAC 在 L=24 下标准误略偏保守；循环移位整周长仍可能保留微弱气象慢周期相关，因此安慰剂 CI 覆盖 0 比例约 91.7% 而非严格 95%。",
            "持续漂移实验区分了单点首达延迟与 30 天累计报警小时：在线保形首报快但两周内吸收漂移，Page CUSUM 首报约 2.5 天但持续锁定且不吸收，参数前沿表公开误报代价。",
        ]
    )
