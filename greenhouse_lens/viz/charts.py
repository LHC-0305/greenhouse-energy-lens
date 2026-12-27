"""Plotly figure builders with embedded data-provenance annotations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from greenhouse_lens.config import (
    ANOMALY_TYPE_LABELS,
    ENERGY_COMPONENT_COLUMNS,
    ENERGY_COMPONENT_LABELS,
    METHOD_COLUMNS,
)

TEAL = "#0F766E"
TEAL_LIGHT = "#14B8A6"
BLUE = "#2563EB"
AMBER = "#D97706"
ORANGE = "#EA580C"
RED = "#DC2626"
SLATE = "#64748B"
LIGHT_SLATE = "#94A3B8"
PURPLE = "#7C3AED"

COMPONENT_COLORS: dict[str, str] = {
    ENERGY_COMPONENT_LABELS[col]: color
    for col, color in zip(
        ENERGY_COMPONENT_COLUMNS,
        ["#EA580C", "#0284C7", "#EAB308", "#14B8A6", "#6366F1", "#94A3B8"],
        strict=True,
    )
}

TEAL_SCALE = [
    [0.0, "#F8FAFC"],
    [0.3, "#99F6E4"],
    [0.7, "#14B8A6"],
    [1.0, "#134E4A"],
]


def _style_fig(
    fig: go.Figure,
    source_note: str,
    title: str | None = None,
    height: int = 420,
    hover_unified: bool = True,
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0.01, "xanchor": "left"} if title else None,
        height=height,
        margin={"l": 50, "r": 30, "t": 64 if title else 48, "b": 45},
        hovermode="x unified" if hover_unified else "closest",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "xanchor": "left", "x": 0},
        font={
            "family": "Inter, PingFang SC, Microsoft YaHei, sans-serif",
            "size": 12,
            "color": "#0F172A",
        },
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
    )
    fig.add_annotation(
        text=source_note,
        xref="paper",
        yref="paper",
        x=1.0,
        y=1.15 if not title else 1.16,
        xanchor="right",
        yanchor="top",
        showarrow=False,
        font={"size": 10, "color": "#64748B"},
        opacity=0.9,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False)
    return fig


def overview_energy_environment_fig(
    df: pd.DataFrame, panel_mode: str, source_note: str
) -> go.Figure:
    """Two-row time series with anomaly markers and optional rangeslider."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.56, 0.44],
        vertical_spacing=0.08,
        specs=[[{}], [{"secondary_y": True}]],
        subplot_titles=("小时耗电量与稳健期望基线（红点为当前融合策略检出）", panel_mode),
    )
    x = df["timestamp"]
    fig.add_trace(
        go.Scatter(
            x=x,
            y=df["energy_total_kwh"],
            name="实际总电量 (kWh)",
            line={"color": TEAL, "width": 1.8},
            fill="tozeroy",
            fillcolor="rgba(15, 118, 110, 0.10)",
        ),
        row=1,
        col=1,
    )
    if "expected_energy_kwh" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df["expected_energy_kwh"],
                name="期望基线 (kWh)",
                line={"color": SLATE, "width": 1.4, "dash": "dash"},
            ),
            row=1,
            col=1,
        )
    if "anomaly_flag" in df.columns:
        flagged = df.loc[df["anomaly_flag"].astype(bool)]
        fig.add_trace(
            go.Scatter(
                x=flagged["timestamp"],
                y=flagged["energy_total_kwh"],
                mode="markers",
                name="融合异常小时",
                marker={"color": RED, "size": 6, "symbol": "circle"},
                hovertemplate="异常时刻 %{x}<br>电量 %{y:.2f} kWh<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if panel_mode == "温度环境":
        for col, name, color, dash in (
            ("outdoor_temp_c", "室外温度", BLUE, "solid"),
            ("indoor_temp_c", "室内温度", ORANGE, "solid"),
            ("target_temp_c", "目标温度", SLATE, "dot"),
        ):
            fig.add_trace(
                go.Scatter(
                    x=x, y=df[col], name=name, line={"color": color, "dash": dash, "width": 1.6}
                ),
                row=2,
                col=1,
                secondary_y=False,
            )
        fig.update_yaxes(title_text="温度 (°C)", row=2, col=1, secondary_y=False)
    elif panel_mode == "辐射与通风":
        fig.add_trace(
            go.Bar(
                x=x,
                y=df["solar_radiation_wm2"],
                name="太阳辐射 (W/m²)",
                marker_color="rgba(234, 179, 8, 0.55)",
            ),
            row=2,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df["ventilation_rate_pct"],
                name="通风开度 (%)",
                line={"color": TEAL, "width": 1.4},
            ),
            row=2,
            col=1,
            secondary_y=True,
        )
        fig.update_yaxes(title_text="辐射 (W/m²)", row=2, col=1, secondary_y=False)
        fig.update_yaxes(title_text="通风 (%)", range=[0, 105], row=2, col=1, secondary_y=True)
    else:
        for col, name, color in (
            ("indoor_humidity_pct", "室内湿度 (%)", TEAL),
            ("outdoor_humidity_pct", "室外湿度 (%)", BLUE),
        ):
            fig.add_trace(
                go.Scatter(x=x, y=df[col], name=name, line={"color": color, "width": 1.5}),
                row=2,
                col=1,
                secondary_y=False,
            )
        fig.add_trace(
            go.Scatter(
                x=x,
                y=df["co2_ppm"],
                name="CO₂ (ppm)",
                line={"color": PURPLE, "width": 1.3, "dash": "dot"},
            ),
            row=2,
            col=1,
            secondary_y=True,
        )
        fig.update_yaxes(
            title_text="相对湿度 (%)", range=[15, 100], row=2, col=1, secondary_y=False
        )
        fig.update_yaxes(title_text="CO₂ (ppm)", row=2, col=1, secondary_y=True)

    fig.update_yaxes(title_text="kWh", row=1, col=1)
    fig.update_xaxes(rangeslider={"visible": True, "thickness": 0.06}, row=2, col=1)
    return _style_fig(fig, source_note, height=620)


def daily_stacked_fig(df: pd.DataFrame, breakdown_available: bool, source_note: str) -> go.Figure:
    """Daily energy consumption by end use, or total when sub-metering is absent."""
    work = df.copy()
    work["date"] = pd.to_datetime(work["timestamp"]).dt.normalize()
    cols = (
        [c for c in ENERGY_COMPONENT_COLUMNS if c in work.columns]
        if breakdown_available
        else ["energy_total_kwh"]
    )
    labels = {c: ENERGY_COMPONENT_LABELS.get(c, "总电量") for c in cols}
    labels["energy_total_kwh"] = "总电量"
    daily = work.groupby("date", as_index=False)[cols].sum()
    long = daily.melt(id_vars="date", value_vars=cols, var_name="component", value_name="kwh")
    long["end_use"] = long["component"].map(labels)
    fig = px.bar(
        long,
        x="date",
        y="kwh",
        color="end_use",
        color_discrete_map={
            **COMPONENT_COLORS,
            "总电量": TEAL,
        },
        labels={"date": "日期", "kwh": "日电量 (kWh)", "end_use": "分项"},
    )
    return _style_fig(fig, source_note, title="逐日能耗构成", height=390)


def energy_heatmap_fig(df: pd.DataFrame, source_note: str) -> go.Figure:
    """Date x hour heatmap of hourly energy."""
    work = df.copy()
    work["date"] = pd.to_datetime(work["timestamp"]).dt.strftime("%m-%d")
    work["hour"] = pd.to_datetime(work["timestamp"]).dt.hour
    pivot = work.pivot_table(
        index="date", columns="hour", values="energy_total_kwh", aggfunc="mean"
    )
    pivot = pivot.reindex(columns=list(range(24)))
    x_labels = [f"{h:02d}:00" for h in range(24)]
    fig = go.Figure(
        go.Heatmap(
            z=pivot.to_numpy(dtype=float),
            x=x_labels,
            y=pivot.index.tolist(),
            colorscale=TEAL_SCALE,
            colorbar={"title": "kWh", "thickness": 12},
            hovertemplate="日期 %{y}<br>时段 %{x}<br>电量 %{z:.2f} kWh<extra></extra>",
        )
    )
    return _style_fig(
        fig, source_note, title="日期 × 小时能耗热力图", height=390, hover_unified=False
    )


def end_use_donut_fig(summary_df: pd.DataFrame, source_note: str) -> go.Figure:
    """Energy end-use share donut."""
    fig = go.Figure(
        go.Pie(
            labels=summary_df["label"],
            values=summary_df["total_kwh"],
            hole=0.58,
            sort=False,
            marker={"colors": [COMPONENT_COLORS.get(x, SLATE) for x in summary_df["label"]]},
            textinfo="percent",
            hovertemplate="%{label}<br>%{value:,.1f} kWh (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(annotations=[{"text": "分项占比", "showarrow": False, "font": {"size": 14}}])
    return _style_fig(fig, source_note, title="累计分项占比", height=390, hover_unified=False)


def typical_profile_fig(df: pd.DataFrame, source_note: str) -> go.Figure:
    """Average diurnal profile with typical lighting schedule background."""
    work = df.copy()
    work["hour"] = pd.to_datetime(work["timestamp"]).dt.hour
    profile = work.groupby("hour", as_index=False)["energy_total_kwh"].mean()
    fig = go.Figure(
        go.Scatter(
            x=profile["hour"],
            y=profile["energy_total_kwh"],
            mode="lines+markers",
            line={"color": TEAL, "width": 2.5},
            marker={"size": 6},
            name="平均小时电量",
        )
    )
    for start, end in ((6, 10), (16, 20)):
        fig.add_vrect(
            x0=start - 0.5,
            x1=end - 0.5,
            fillcolor="rgba(234, 179, 8, 0.10)",
            line_width=0,
            annotation_text="常见补光时段" if start == 6 else None,
            annotation_position="top left",
        )
    fig.update_xaxes(tickmode="array", tickvals=list(range(0, 24, 2)))
    fig.update_yaxes(title_text="平均 kWh/h")
    return _style_fig(fig, source_note, title="典型日内负荷节律", height=330)


def end_use_area_fig(df: pd.DataFrame, daily: bool, source_note: str) -> go.Figure:
    """Stacked area chart of available end-use components."""
    cols = [c for c in ENERGY_COMPONENT_COLUMNS if c in df.columns]
    work = df.copy()
    if daily:
        work["bucket"] = pd.to_datetime(work["timestamp"]).dt.normalize()
        agg = work.groupby("bucket", as_index=False)[cols].sum()
        x_col = "bucket"
    else:
        agg = work.rename(columns={"timestamp": "bucket"})
        x_col = "bucket"
    label_map = {c: ENERGY_COMPONENT_LABELS[c] for c in cols}
    long = agg.melt(id_vars=x_col, value_vars=cols, var_name="component", value_name="kwh")
    long["分项"] = long["component"].map(label_map)
    fig = px.area(
        long,
        x=x_col,
        y="kwh",
        color="分项",
        color_discrete_map=COMPONENT_COLORS,
        labels={x_col: "时间", "kwh": "kWh"},
    )
    return _style_fig(fig, source_note, title="分项能耗堆叠构成（会计加总口径）", height=420)


def attribution_waterfall_fig(waterfall_df: pd.DataFrame, source_note: str) -> go.Figure:
    """Additive bridge from reference prediction to observed mean energy."""
    values = waterfall_df["value_kwh"].to_numpy(dtype=float)
    text_values = [
        f"{v:.2f}" if m != "relative" else f"{v:+.2f}"
        for v, m in zip(values, waterfall_df["measure"], strict=True)
    ]
    fig = go.Figure(
        go.Waterfall(
            x=waterfall_df["label"],
            y=values,
            measure=waterfall_df["measure"],
            text=text_values,
            textposition="outside",
            connector={"line": {"color": LIGHT_SLATE, "dash": "dot"}},
            increasing={"marker": {"color": ORANGE}},
            decreasing={"marker": {"color": TEAL_LIGHT}},
            totals={"marker": {"color": TEAL}},
            hovertemplate="%{x}<br>%{y:.2f} kWh<extra></extra>",
        )
    )
    fig.update_yaxes(title_text="每小时电量 (kWh)")
    fig = _style_fig(
        fig, source_note, title="驱动因素加性分解桥（橙色推升 / 青绿拉低）", height=470
    )
    fig.update_xaxes(tickangle=-25)
    fig.update_layout(margin={"l": 55, "r": 30, "t": 80, "b": 110})
    return fig


def permutation_importance_fig(perm_df: pd.DataFrame, source_note: str) -> go.Figure:
    """Held-out group permutation importance (MAE increase in kWh)."""
    fig = go.Figure(
        go.Bar(
            x=perm_df["importance_mean_kwh"],
            y=perm_df["group"],
            orientation="h",
            error_x={"type": "data", "array": perm_df["importance_std_kwh"], "color": SLATE},
            marker_color=TEAL,
            text=[f"{v:.2f}" for v in perm_df["importance_mean_kwh"]],
            textposition="outside",
            hovertemplate="%{y}<br>MAE 增量 %{x:.3f} kWh<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="时间留出集 MAE 增量 (kWh)")
    return _style_fig(
        fig, source_note, title="组别置换重要性（后 20% 时间留出集，误差棒为标准差）", height=420
    )


def actual_vs_predicted_fig(
    df: pd.DataFrame, predictions: np.ndarray, source_note: str
) -> go.Figure:
    """Two-panel diagnostic: predicted vs observed scatter and residual over time."""
    y = df["energy_total_kwh"].to_numpy(dtype=float)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("模型预测 vs 实际观测", "全拟合残差随时间分布（观测 - 预测）"),
        horizontal_spacing=0.1,
    )
    lo = float(min(y.min(), predictions.min())) - 1.0
    hi = float(max(y.max(), predictions.max())) + 1.0
    fig.add_trace(
        go.Scatter(
            x=y,
            y=predictions,
            mode="markers",
            marker={"color": "rgba(15, 118, 110, 0.45)", "size": 5},
            name="样本点",
            hovertemplate="实际 %{x:.2f} kWh<br>预测 %{y:.2f} kWh<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            line={"color": RED, "dash": "dash"},
            name="理想线 y=x",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=y - predictions,
            mode="markers",
            marker={"color": SLATE, "size": 4, "opacity": 0.55},
            name="残差",
        ),
        row=1,
        col=2,
    )
    fig.add_hline(y=0, line={"color": TEAL, "dash": "dash"}, row=1, col=2)
    fig.update_xaxes(title_text="实际 kWh", row=1, col=1)
    fig.update_yaxes(title_text="预测 kWh", row=1, col=1)
    fig.update_yaxes(title_text="残差 kWh", row=1, col=2)
    return _style_fig(fig, source_note, height=380, hover_unified=False)


def method_metrics_fig(
    metrics_df: pd.DataFrame, has_ground_truth: bool, source_note: str
) -> go.Figure:
    """Detector metric comparison or flagged-hour counts when ground truth is absent."""
    if has_ground_truth:
        long = metrics_df.melt(
            id_vars="method_label",
            value_vars=["precision", "recall", "f1"],
            var_name="metric",
            value_name="value",
        )
        name_map = {"precision": "精确率 Precision", "recall": "召回率 Recall", "f1": "F1"}
        long["指标"] = long["metric"].map(name_map)
        fig = px.bar(
            long,
            x="method_label",
            y="value",
            color="指标",
            barmode="group",
            color_discrete_map={
                "精确率 Precision": BLUE,
                "召回率 Recall": TEAL,
                "F1": AMBER,
            },
            text_auto=".2f",
            labels={"method_label": "检测方法 / 融合策略", "value": "得分（0–1）"},
        )
        fig.update_yaxes(range=[0, 1.12])
        return _style_fig(fig, source_note, title="合成真值口径下的方法对比", height=390)

    fig = go.Figure(
        go.Bar(
            x=metrics_df["method_label"],
            y=metrics_df["flagged_hours"],
            marker_color=[BLUE, PURPLE, AMBER, TEAL][: len(metrics_df)],
            text=metrics_df["flagged_hours"],
            textposition="outside",
        )
    )
    fig.update_yaxes(title_text="标记小时数")
    return _style_fig(fig, source_note, title="各方法标记小时数（外部数据无合成真值）", height=390)


def type_recall_heatmap_fig(type_metrics: pd.DataFrame, source_note: str) -> go.Figure:
    """Per-injected-type recall matrix highlighting detector complementarity."""
    row_order = [v for k, v in ANOMALY_TYPE_LABELS.items() if k != "normal"]
    col_order = [
        METHOD_COLUMNS["rule"],
        METHOD_COLUMNS["residual"],
        METHOD_COLUMNS["isolation"],
        "当前融合策略",
    ]
    pivot = type_metrics.pivot(index="type_label", columns="method_label", values="recall")
    pivot = pivot.reindex(index=row_order, columns=col_order)
    z = pivot.to_numpy(dtype=float)
    text = [[f"{v:.0%}" if np.isfinite(v) else "-" for v in row] for row in z]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            zmin=0.0,
            zmax=1.0,
            text=text,
            texttemplate="%{text}",
            colorscale=[
                [0.0, "#FEE2E2"],
                [0.5, "#FEF3C7"],
                [1.0, "#99F6E4"],
            ],
            colorbar={"title": "召回率", "tickformat": ".0%"},
            hovertemplate="类型 %{y}<br>方法 %{x}<br>召回率 %{z:.1%}<extra></extra>",
        )
    )
    return _style_fig(
        fig,
        source_note,
        title="不同异常类型的召回率矩阵（越互补越说明多方法融合有必要）",
        height=420,
        hover_unified=False,
    )


def method_overlap_fig(detection_df: pd.DataFrame, source_note: str) -> go.Figure:
    """Distribution of non-empty method combinations among flagged hours."""
    flagged = detection_df.loc[detection_df["vote_count"] > 0]
    counts = (
        flagged.groupby("method_signature")
        .size()
        .rename("hours")
        .reset_index()
        .sort_values("hours", ascending=True)
    )
    fig = go.Figure(
        go.Bar(
            x=counts["hours"],
            y=counts["method_signature"],
            orientation="h",
            marker_color=TEAL,
            text=counts["hours"],
            textposition="outside",
        )
    )
    fig.update_xaxes(title_text="小时数")
    return _style_fig(
        fig, source_note, title="各检出方法组合的小时分布（用于解释投票融合）", height=380
    )


def anomaly_timeseries_fig(
    detection_df: pd.DataFrame, config_z_threshold: float, source_note: str
) -> go.Figure:
    """Energy vs expected baseline plus robust residual z-score below."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.58, 0.42],
        vertical_spacing=0.08,
        subplot_titles=(
            "实际总电量 vs 稳健期望基线",
            "滚动中位数 + 全局 MAD 标准化残差（0–1 分映射）",
        ),
    )
    x = detection_df["timestamp"]
    fig.add_trace(
        go.Scatter(
            x=x,
            y=detection_df["energy_total_kwh"],
            name="实际电量 (kWh)",
            line={"color": TEAL, "width": 1.6},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=detection_df["expected_energy_kwh"],
            name="期望基线 (kWh)",
            line={"color": SLATE, "width": 1.5, "dash": "dash"},
        ),
        row=1,
        col=1,
    )
    flagged = detection_df.loc[detection_df["anomaly_flag"]]
    fig.add_trace(
        go.Scatter(
            x=flagged["timestamp"],
            y=flagged["energy_total_kwh"],
            mode="markers",
            name="融合检出点",
            marker={"color": RED, "size": 7, "symbol": "circle-open", "line": {"width": 1.8}},
            hovertemplate="时刻 %{x}<br>电量 %{y:.2f} kWh<extra></extra>",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=detection_df["robust_z"],
            name="稳健 Z",
            line={"color": PURPLE, "width": 1.4},
        ),
        row=2,
        col=1,
    )
    for y_val, label in (
        (config_z_threshold, "+阈值"),
        (-config_z_threshold, "-阈值"),
        (0.0, "零线"),
    ):
        fig.add_hline(
            y=y_val,
            line={
                "color": RED if y_val else LIGHT_SLATE,
                "dash": "dot" if y_val else "solid",
                "width": 1,
            },
            annotation_text=label if y_val > 0 else None,
            row=2,
            col=1,
        )
    fig.update_yaxes(title_text="kWh/h", row=1, col=1)
    fig.update_yaxes(title_text="Robust Z", row=2, col=1)
    return _style_fig(fig, source_note, height=610)


def alert_context_fig(
    detection_df: pd.DataFrame, event_row: pd.Series, source_note: str
) -> go.Figure:
    """Energy and indoor temperature context around a selected alert event (±12h)."""
    start_pos = max(0, int(event_row["start_pos"]) - 12)
    end_pos = min(len(detection_df), int(event_row["end_pos"]) + 13)
    window = detection_df.iloc[start_pos:end_pos]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.56, 0.44],
        vertical_spacing=0.09,
        subplot_titles=("事件前后 ±12h 电量与基线", "事件前后室内温度与目标设定"),
    )
    x = window["timestamp"]
    fig.add_trace(
        go.Scatter(
            x=x, y=window["energy_total_kwh"], name="实际电量", line={"color": TEAL, "width": 2}
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=window["expected_energy_kwh"],
            name="期望基线",
            line={"color": SLATE, "dash": "dash", "width": 1.6},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=window["indoor_temp_c"],
            name="室内温度",
            line={"color": ORANGE, "width": 1.8},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=window["target_temp_c"],
            name="目标温度",
            line={"color": SLATE, "dash": "dot", "width": 1.5},
        ),
        row=2,
        col=1,
    )
    for row in (1, 2):
        fig.add_vrect(
            x0=event_row["start_time"],
            x1=event_row["end_time"],
            fillcolor="rgba(220, 38, 38, 0.13)",
            line_width=0,
            annotation_text="事件窗口" if row == 1 else None,
            annotation_position="top left",
            row=row,
            col=1,
        )
    fig.update_yaxes(title_text="kWh", row=1, col=1)
    fig.update_yaxes(title_text="°C", row=2, col=1)
    return _style_fig(fig, source_note, title=f"事件证据回放：{event_row['event_id']}", height=560)


def counterfactual_fig(cf_hourly: pd.DataFrame, source_note: str) -> go.Figure:
    """Model baseline vs scenario predictions and hourly predicted delta."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.58, 0.42],
        vertical_spacing=0.08,
        subplot_titles=("模型基准预测 vs 情景预测", "模型预测差值（情景 - 基准）"),
    )
    x = cf_hourly["timestamp"]
    fig.add_trace(
        go.Scatter(
            x=x,
            y=cf_hourly["model_baseline_kwh"],
            name="模型基准预测",
            line={"color": SLATE, "width": 1.5, "dash": "dash"},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=cf_hourly["model_scenario_kwh"],
            name="情景模型预测",
            line={"color": TEAL, "width": 1.8},
        ),
        row=1,
        col=1,
    )
    delta = cf_hourly["predicted_delta_kwh"].to_numpy(dtype=float)
    colors = [ORANGE if v >= 0 else TEAL_LIGHT for v in delta]
    fig.add_trace(
        go.Bar(x=x, y=delta, name="预测差值 (kWh/h)", marker_color=colors, marker_opacity=0.8),
        row=2,
        col=1,
    )
    fig.add_hline(y=0, line={"color": SLATE, "width": 1}, row=2, col=1)
    fig.update_yaxes(title_text="kWh/h", row=1, col=1)
    fig.update_yaxes(title_text="Δ kWh/h", row=2, col=1)
    return _style_fig(fig, source_note, height=560)
