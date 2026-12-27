"""Alert event grouping, risk ranking, evidence and session-local workflow."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from greenhouse_lens.config import ALERT_STATUSES

EVENT_COLUMNS = [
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
    "peak_energy_kwh",
    "mean_energy_kwh",
    "estimated_excess_kwh",
    "max_abs_temp_dev_c",
    "peak_score",
    "evidence",
    "inspection_advice",
    "start_pos",
    "end_pos",
]


def _severity_from_risk(risk_index: float) -> str:
    if risk_index >= 70.0:
        return "严重"
    if risk_index >= 50.0:
        return "高"
    if risk_index >= 30.0:
        return "中"
    return "低"


def _classify_event(group: pd.DataFrame, area_m2: float) -> tuple[str, list[str], list[str]]:
    scale = max(area_m2 / 1000.0, 0.05)
    off_light_share = float(
        ((group["is_lighting_schedule"] < 0.5) & (group["lighting_kw"] > 8.0 * scale)).mean()
    )
    flat_share = float(group["flatline_flag"].mean())
    vent_share = float((group["ventilation_rate_pct"] >= 75.0).mean())
    dev_series = group.loc[group["setpoint_change_age_h"] >= 2.0, "temp_deviation_c"]
    mean_abs_dev = float(dev_series.abs().mean()) if len(dev_series) else 0.0
    excess_values = np.maximum(
        0.0, group["energy_total_kwh"].to_numpy() - group["expected_energy_kwh"].to_numpy()
    )
    mean_excess = float(excess_values.mean())
    night_share = float(((group["hour_of_day"] >= 22) | (group["hour_of_day"] <= 6)).mean())

    if flat_share >= 0.5:
        kind = "表计读数恒值"
        evidence = [f"事件内 {flat_share:.0%} 小时出现低方差恒值，且室外温度仍在变化。"]
        advice = [
            "核对接表通信、脉冲采集器与电表冻结或掉线记录。",
            "用便携表计对比现场读数，确认是否为采集链路问题。",
        ]
    elif off_light_share >= 0.5:
        kind = "非计划补光"
        evidence = [f"事件内 {off_light_share:.0%} 小时处于非计划补光时段但补光功率偏高。"]
        advice = [
            "检查补光灯定时器、接触器粘连与手动旁路开关。",
            "核对班组临时补光记录，确认是否有未登记的人工 override。",
        ]
    elif vent_share >= 0.5 and mean_abs_dev >= 1.0:
        kind = "通风异常开启"
        evidence = [
            f"事件内 {vent_share:.0%} 小时通风开度达到 75% 以上，平均室温偏差 {mean_abs_dev:.2f}°C。"
        ]
        advice = [
            "检查侧窗或天窗执行器位置反馈与机械限位。",
            "排查风雨传感器信号、控制回路卡滞及门窗密封状态。",
        ]
    elif mean_abs_dev >= 1.5:
        kind = "温控偏离设定"
        direction = "偏高" if float(dev_series.mean()) > 0 else "偏低"
        evidence = [f"室温整体{direction}于设定值，事件平均绝对偏差 {mean_abs_dev:.2f}°C。"]
        advice = [
            "检查热泵出水温度、阀门开度与温度传感器偏差。",
            "核对温度设定是否被临时修改，检查分区阀门内漏。",
        ]
    elif night_share >= 0.5 and mean_excess > 0:
        kind = "基础负荷偏高"
        evidence = [f"夜间时段持续正残差，平均每异常小时高于稳健基线 {mean_excess:.1f} kWh。"]
        advice = [
            "核查夜间未断电的循环泵、除湿机、风机或灌溉设备待机功率。",
            "比对夜间配电支路电流，定位持续耗电回路。",
        ]
    else:
        kind = "异常能耗波动"
        evidence = [f"多变量组合偏离历史模式，平均每异常小时正残差 {mean_excess:.1f} kWh。"]
        advice = [
            "核对事件前后 12 小时负荷曲线、设备启停与生产日志。",
            "检查室外气象突变、电网波动或短时大功率设备接入。",
        ]

    evidence.append(
        f"最高融合强度分 {group['anomaly_score'].max():.2f}，最大票数 {int(group['vote_count'].max())}/3。"
    )
    advice.append("建议仅用于人工巡检排序，不直接下发任何控制指令。")
    return kind, evidence, advice


def group_alert_events(
    detection_df: pd.DataFrame,
    area_m2: float = 1000.0,
    merge_gap_hours: int = 0,
) -> pd.DataFrame:
    """Group consecutive flagged hourly rows into reviewable alert events.

    ``start_pos`` and ``end_pos`` are inclusive positional indices in ``detection_df.reset_index(drop=True)``.
    """
    work = detection_df.reset_index(drop=True)
    flagged = work.loc[work["anomaly_flag"].astype(bool)].copy()
    if flagged.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    flagged["event_source_pos"] = flagged.index.to_numpy()
    flagged = flagged.reset_index(drop=True)

    timestamps = pd.to_datetime(flagged["timestamp"]).reset_index(drop=True)
    max_gap = pd.Timedelta(hours=1 + max(0, int(merge_gap_hours)))
    group_ids = timestamps.diff().gt(max_gap).fillna(True).cumsum()
    scale_hours_ref = max(10.0, 30.0 * (area_m2 / 1000.0))

    rows: list[dict[str, object]] = []
    for _, group in flagged.groupby(group_ids, sort=True):
        start_ts = pd.Timestamp(group["timestamp"].iloc[0])
        last_ts = pd.Timestamp(group["timestamp"].iloc[-1])
        span_hours = float((last_ts - start_ts).total_seconds() / 3600.0 + 1.0)
        excess = np.maximum(
            0.0, group["energy_total_kwh"].to_numpy() - group["expected_energy_kwh"].to_numpy()
        )
        excess_total = float(excess.sum())
        peak_score = float(group["anomaly_score"].max())
        max_dev = float(group["temp_deviation_c"].abs().max())

        risk = 100.0 * (
            0.45 * peak_score
            + 0.25 * min(1.0, excess_total / (scale_hours_ref * span_hours))
            + 0.20 * min(1.0, span_hours / 8.0)
            + 0.10 * min(1.0, max_dev / 3.0)
        )
        kind, evidence, advice = _classify_event(group, area_m2)
        triggered = [
            label
            for col, label in (
                ("rule_flag", "规则阈值"),
                ("residual_flag", "稳健残差"),
                ("isolation_flag", "孤立森林"),
            )
            if bool(group[col].any())
        ]
        rows.append(
            {
                "event_id": "TEMP",
                "start_time": start_ts,
                "end_time": last_ts + pd.Timedelta(hours=1),
                "duration_hours": round(span_hours, 1),
                "flagged_hours": int(len(group)),
                "risk_index": round(float(risk), 1),
                "severity": _severity_from_risk(float(risk)),
                "primary_type": kind,
                "max_votes": int(group["vote_count"].max()),
                "methods_triggered": " / ".join(triggered),
                "peak_energy_kwh": round(float(group["energy_total_kwh"].max()), 2),
                "mean_energy_kwh": round(float(group["energy_total_kwh"].mean()), 2),
                "estimated_excess_kwh": round(excess_total, 2),
                "max_abs_temp_dev_c": round(max_dev, 2),
                "peak_score": round(peak_score, 3),
                "evidence": " | ".join(evidence),
                "inspection_advice": " | ".join(advice),
                "start_pos": int(group["event_source_pos"].iloc[0]),
                "end_pos": int(group["event_source_pos"].iloc[-1]),
            }
        )

    events = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    # Stable IDs are based on chronological order; table display can still sort by risk.
    chrono_order = events.sort_values("start_time").index
    id_map = {
        row_idx: f"AL-{events.loc[row_idx, 'start_time'].strftime('%Y%m%d')}-{seq:03d}"
        for seq, row_idx in enumerate(chrono_order, start=1)
    }
    events["event_id"] = events.index.map(id_map)
    return events.sort_values(["risk_index", "start_time"], ascending=[False, True]).reset_index(
        drop=True
    )


def ensure_alert_records(
    events: pd.DataFrame, store: dict[str, dict[str, str]] | None
) -> dict[str, dict[str, str]]:
    """Ensure every event has a workflow record without resetting saved edits."""
    records = {k: dict(v) for k, v in (store or {}).items()}
    event_ids = events["event_id"].tolist() if not events.empty else []
    for event_id in event_ids:
        if event_id not in records:
            records[event_id] = {
                "status": "待确认",
                "owner": "",
                "note": "",
                "updated_at": "尚未处理",
            }
        elif records[event_id].get("status") not in ALERT_STATUSES:
            records[event_id]["status"] = "待确认"
    return records


def apply_alert_update(
    records: dict[str, dict[str, str]],
    event_id: str,
    status: str,
    owner: str,
    note: str,
    now: datetime | None = None,
) -> dict[str, dict[str, str]]:
    """Return an updated shallow copy for predictable session-state updates."""
    if status not in ALERT_STATUSES:
        raise ValueError(f"无效处置状态：{status}")
    timestamp = now or datetime.now()
    updated = {k: dict(v) for k, v in records.items()}
    updated[event_id] = {
        "status": status,
        "owner": str(owner or "").strip(),
        "note": str(note or "").strip(),
        "updated_at": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
    }
    return updated


def merge_records_into_events(
    events: pd.DataFrame, records: dict[str, dict[str, str]]
) -> pd.DataFrame:
    """Attach workflow columns to an event table for display and export."""
    merged = events.copy()
    for col, default in (("status", "待确认"), ("owner", ""), ("note", ""), ("updated_at", "")):
        merged[col] = merged["event_id"].map(
            lambda eid, c=col, d=default: records.get(eid, {}).get(c, d)
        )
    return merged


def records_audit_table(records: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Return workflow records as a tidy table."""
    rows = [{"event_id": event_id, **record} for event_id, record in records.items()]
    if not rows:
        return pd.DataFrame(columns=["event_id", "status", "owner", "note", "updated_at"])
    return pd.DataFrame(rows).sort_values("updated_at", ascending=False).reset_index(drop=True)
