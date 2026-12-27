"""Tests for anomaly detectors (leak-free predictions) and alert event workflows."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from greenhouse_lens.alerts.service import (
    EVENT_COLUMNS,
    apply_alert_update,
    ensure_alert_records,
    group_alert_events,
    merge_records_into_events,
    records_audit_table,
)
from greenhouse_lens.analytics.anomaly import DetectorConfig, run_anomaly_detection
from greenhouse_lens.config import (
    ANOMALY_IF_FEATURES,
    ENERGY_COMPONENT_COLUMNS,
    EXPECTED_BASELINE_FEATURES,
    GROUND_TRUTH_COLUMNS,
    SEVERITY_ORDER,
)


def test_anomaly_feature_whitelists_clean():
    forbidden = set(GROUND_TRUTH_COLUMNS) | set(ENERGY_COMPONENT_COLUMNS)
    assert set(ANOMALY_IF_FEATURES).isdisjoint(forbidden)
    assert set(EXPECTED_BASELINE_FEATURES).isdisjoint(forbidden)
    # Ventilation must not raise its own expected baseline and mask its heat loss.
    assert "ventilation_rate_pct" not in EXPECTED_BASELINE_FEATURES
    # Residual context lets IF distinguish mild afternoon surges from normal cold mornings.
    assert "residual_kwh" in ANOMALY_IF_FEATURES


def test_rule_detector_zero_false_positives_on_clean_series():
    clean = generate_clean()
    det = run_anomaly_detection(clean, DetectorConfig(strategy="vote"))
    rule_row = det.metrics.set_index("method").loc["rule"]
    ens_row = det.metrics.set_index("method").loc["ensemble"]
    assert int(rule_row["fp"]) == 0
    assert int(rule_row["flagged_hours"]) == 0
    assert int(ens_row["fp"]) / len(clean) < 0.05


def generate_clean():
    from greenhouse_lens.data.generator import generate_synthetic_data

    return generate_synthetic_data("winter", days=21, seed=11, inject_anomalies=False)


def test_default_vote_performance_on_synthetic_truth(winter_detection, winter_df):
    assert winter_detection.has_ground_truth
    m = winter_detection.metrics.set_index("method")
    assert set(m.index) == {"rule", "residual", "isolation", "ensemble"}
    ens = m.loc["ensemble"]
    assert float(ens["precision"]) >= 0.85
    assert float(ens["recall"]) >= 0.80
    assert int(ens["tp"]) + int(ens["fn"]) == int(winter_df["synthetic_anomaly_flag"].sum())
    assert not winter_detection.type_metrics.empty


@pytest.mark.parametrize("strategy", ["any", "all"])
def test_fusion_strategy_flag_monotonicity(winter_df, winter_detection, strategy):
    det = run_anomaly_detection(winter_df, DetectorConfig(strategy=strategy))
    vote_hours = int(winter_detection.data["anomaly_flag"].sum())
    other_hours = int(det.data["anomaly_flag"].sum())
    if strategy == "any":
        assert other_hours >= vote_hours
    else:
        assert other_hours <= vote_hours


def test_detector_config_validation():
    with pytest.raises(ValueError):
        DetectorConfig(strategy="nonexistent")
    with pytest.raises(ValueError):
        DetectorConfig(contamination=0.9)
    with pytest.raises(ValueError):
        DetectorConfig(residual_z_threshold=0)


def test_ground_truth_never_changes_predictions(winter_df):
    baseline = run_anomaly_detection(winter_df)
    tampered = winter_df.copy()
    tampered["synthetic_anomaly_flag"] = 1 - tampered["synthetic_anomaly_flag"]
    tampered["synthetic_anomaly_type"] = np.where(
        tampered["synthetic_anomaly_flag"] == 1, "power_surge", "normal"
    )
    det_tampered = run_anomaly_detection(tampered)
    for col in ("rule_flag", "residual_flag", "isolation_flag", "anomaly_flag"):
        assert np.array_equal(baseline.data[col].to_numpy(), det_tampered.data[col].to_numpy())
    assert not baseline.metrics["precision"].equals(det_tampered.metrics["precision"])

    no_labels = winter_df.drop(columns=list(GROUND_TRUTH_COLUMNS))
    det_unlabeled = run_anomaly_detection(no_labels)
    assert not det_unlabeled.has_ground_truth
    assert np.array_equal(
        baseline.data["anomaly_flag"].to_numpy(), det_unlabeled.data["anomaly_flag"].to_numpy()
    )


def test_external_data_metrics_are_nan_not_zero(external_full_df):
    det = run_anomaly_detection(external_full_df)
    assert not det.has_ground_truth
    assert det.metrics["precision"].isna().all()
    assert det.metrics["tp"].isna().all()
    assert det.type_metrics.empty
    assert det.data["anomaly_flag"].dtype == bool


def test_residual_detector_catches_power_surge(winter_detection):
    tm = winter_detection.type_metrics
    row = tm[(tm["type_code"] == "power_surge") & (tm["method"] == "residual")]
    assert len(row) == 1
    assert float(row.iloc[0]["recall"]) >= 0.75


def test_short_series_rejected(winter_df):
    with pytest.raises(ValueError, match="24"):
        run_anomaly_detection(winter_df.iloc[:12])


@pytest.mark.parametrize("merge_gap", [0, 2])
def test_group_alert_events_integrity(winter_detection, merge_gap):
    data = winter_detection.data
    events = group_alert_events(data, area_m2=1000.0, merge_gap_hours=merge_gap)
    assert not events.empty
    assert list(events.columns) == EVENT_COLUMNS
    assert events["event_id"].is_unique
    assert all(str(eid).startswith("AL-") for eid in events["event_id"])
    assert ((events["risk_index"] >= 0) & (events["risk_index"] <= 100)).all()
    assert set(events["severity"]).issubset(set(SEVERITY_ORDER))
    assert (events["flagged_hours"] <= events["duration_hours"]).all()

    for row in events.itertuples():
        expected_sev = (
            "严重"
            if row.risk_index >= 70
            else "高"
            if row.risk_index >= 50
            else "中"
            if row.risk_index >= 30
            else "低"
        )
        assert row.severity == expected_sev
        assert (row.risk_index >= 70 and row.severity == "严重") or row.risk_index < 70

    assert events["risk_index"].is_monotonic_decreasing
    chrono = events.sort_values("start_time")
    assert (
        chrono["start_time"].iloc[1:].to_numpy() >= chrono["end_time"].iloc[:-1].to_numpy()
    ).all()

    if merge_gap == 0:
        for row in events.head(5).itertuples():
            window = data.iloc[row.start_pos : row.end_pos + 1]
            assert window["anomaly_flag"].all()


def test_group_alert_events_empty_input(winter_detection):
    data = winter_detection.data.copy()
    data["anomaly_flag"] = False
    events = group_alert_events(data)
    assert events.empty
    assert list(events.columns) == EVENT_COLUMNS


def test_workflow_records_lifecycle_and_immutability(winter_detection):
    events = group_alert_events(winter_detection.data)
    records = ensure_alert_records(events, None)
    assert set(records) == set(events["event_id"])
    assert all(v["status"] == "待确认" for v in records.values())

    eid = events.iloc[0]["event_id"]
    snapshot_before = {k: dict(v) for k, v in records.items()}
    updated = apply_alert_update(
        records,
        eid,
        status="跟进中",
        owner=" 值班员A ",
        note=" 已巡检 ",
        now=datetime(2026, 3, 1, 12, 30, 5),
    )
    assert records == snapshot_before  # Original dict untouched.
    assert updated[eid]["status"] == "跟进中"
    assert updated[eid]["owner"] == "值班员A"
    assert updated[eid]["note"] == "已巡检"
    assert updated[eid]["updated_at"] == "2026-03-01 12:30:05"

    with pytest.raises(ValueError):
        apply_alert_update(updated, eid, status="已报销", owner="", note="")

    merged = merge_records_into_events(events, updated)
    assert str(merged.loc[merged["event_id"] == eid, "status"].iloc[0]) == "跟进中"
    audit = records_audit_table(updated)
    assert len(audit) == len(events)
    assert list(audit.columns) == ["event_id", "status", "owner", "note", "updated_at"]
    assert records_audit_table({}).empty
