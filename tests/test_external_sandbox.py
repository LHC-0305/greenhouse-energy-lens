"""Tests for D-03 and D-05 non-energy pipeline sandbox, hard flags and anti-drift locks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from greenhouse_lens.analytics.external_sandbox import (
    CO2_OUTDOOR_ASSUMED_PPM,
    D03_EXPECTED_SHA256,
    D03_SANDBOX_META,
    D05_EXPECTED_SHA256,
    D05_SANDBOX_META,
    U_HEAT_PROXY_COEFF_W_M2K,
    analyze_d05_sandbox,
    build_d03_state_and_proxy,
    build_d05_hysteresis_expected,
    build_d05_relative_minutes,
    load_d03_files,
    load_d05_full_data,
    strip_weather_columns,
    verify_cached_d03,
    verify_cached_d05,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
D03_CACHE_ROOT = REPO_ROOT / "data/external/pipeline_sandbox/d03/GH_Lettuce/Koidra.AGC2022.1"
D05_CACHE_FILE = REPO_ROOT / "data/external/pipeline_sandbox/d05/Full Data Set.csv"


def test_sandbox_hard_flags_code_constants():
    """Three-place hard flags part 1 (code constants): energy_measured False, climate != Shenyang."""
    for meta in (D03_SANDBOX_META, D05_SANDBOX_META):
        assert meta["energy_measured"] is False
        assert meta["climate_zone"] != "Shenyang"
        assert isinstance(meta["climate_zone"], str) and len(meta["climate_zone"]) > 5
        assert meta["role"] == "pipeline_sandbox"
        assert meta["used_in_model"] is False


def test_d03_expected_checksums_locked():
    """D-03 expected SHA-256 checksums match verified raw file digests."""
    assert D03_EXPECTED_SHA256["Reference/GreenhouseClimate.csv"].startswith("a58349fab639dae5")
    assert D03_EXPECTED_SHA256["Reference/GreenhouseControls.csv"].startswith("2ad2261352ceafd1")
    assert D03_EXPECTED_SHA256["weather.csv"].startswith("cb60a6ec04a090e6")
    assert len(D03_EXPECTED_SHA256) == 3
    for sha in D03_EXPECTED_SHA256.values():
        assert len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)


def test_d03_uheat_proxy_formula_and_co2_assumption():
    """u_heat=(Tpipe-Tair)*5 proxy formula and 420 ppm assumed outdoor CO2 (never read as measured)."""
    df = pd.DataFrame(
        {
            "Tair": [20.0, 22.0, 21.0],
            "Rhair": [60.0, 62.0, 61.0],
            "CO2air": [800.0, 900.0, 850.0],
            "Tpipe": [40.0, 0.0, 26.0],  # second row heating off Tpipe=0 gives negative proxy value
            "VentLee": [10.0, 20.0, 15.0],
            "VentWind": [5.0, 10.0, 8.0],
        }
    )
    out = build_d03_state_and_proxy(df)
    assert U_HEAT_PROXY_COEFF_W_M2K == 5.0 and CO2_OUTDOOR_ASSUMED_PPM == 420.0
    assert np.allclose(out["u_heat_proxy_w_m2"].to_numpy()[:2], [100.0, -110.0])
    assert out["heating_positive_flag"].tolist()[:2] == [True, False]
    assert out["u_heat_positive_only_proxy_w_m2"].tolist()[:2] == [100.0, 0.0]
    assert (out["co2_outdoor_assumed_ppm"] == 420.0).all()
    assert out.attrs["energy_measured"] is False and out.attrs["climate_zone"] != "Shenyang"


def test_d03_weather_trailing_space_columns_stripped():
    """Real weather.csv header quirk: 'Tout ' and 'Pyrgeo ' trailing spaces removed."""
    raw = pd.DataFrame(
        {"Date": ["2/1/2022 0:00"], "Tout ": [3.2], "Pyrgeo ": [120.0], "Iglob": [119.5]}
    )
    clean = strip_weather_columns(raw)
    assert "Tout" in clean.columns and "Pyrgeo" in clean.columns
    assert all(c == c.strip() for c in clean.columns)


def test_d03_real_cached_files_state_transition_replay():
    """Real D-03 replay if self-fetched into local git-ignored cache (else explicit skip)."""
    if not (D03_CACHE_ROOT / "Reference/GreenhouseClimate.csv").is_file():
        pytest.skip(
            "D-03 未自拉取至本地缓存（运行 fetch_greenhouse_sandbox_data.py 获取），逻辑测试已由受控输入覆盖"
        )
    clim, ctrl, wea = load_d03_files(D03_CACHE_ROOT)
    assert len(clim) == 12384 and len(ctrl) == 12384
    assert "Tout" in wea.columns and "Pyrgeo" in wea.columns
    out = build_d03_state_and_proxy(clim)
    assert len(out) == 12383
    assert out["Tair"].between(10.0, 35.0).mean() > 0.99
    assert out["CO2air"].between(300.0, 1200.0).mean() > 0.99
    assert (out.loc[out["heating_positive_flag"], "u_heat_proxy_w_m2"] > 0).all()
    assert out.attrs["energy_measured"] is False and out.attrs["climate_zone"] != "Shenyang"


def test_d05_relative_minutes_ignores_bad_date_column():
    """Raw Date years anomalous (e.g. 1931/12/22): progression follows row order + Time rollover only."""
    df = pd.DataFrame(
        {
            "Date": ["1931/12/22", "1931/12/22", "2014/06/23", "2014/06/23"],
            "Time": ["23:50:00", "23:55:00", "00:00:00", "00:10:00"],
        }
    )
    rm = build_d05_relative_minutes(df)
    assert np.allclose(rm.to_numpy(), [0.0, 5.0, 10.0, 20.0])
    assert (np.diff(rm.to_numpy()) > 0).all()


def test_d05_hysteresis_and_spatial_gradient_rules():
    """30 C on / 22 C off 8 C hysteresis state machine and spatial gradient anomaly detection."""
    t = pd.Series([20.0, 30.5, 26.0, 22.0, 31.0, 25.0, 29.0, 21.5])
    exp = build_d05_hysteresis_expected(t)
    assert exp.tolist() == [False, True, True, False, True, True, True, False]
    df = pd.DataFrame(
        {
            "Temperature Front": [20.0, 40.0],
            "Temperature Middle": [25.0, 25.0],
            "Temperature Back": [20.0, 20.0],
            "Humidity Middle": [50.0, 55.0],
            "Fan/Wet Wall State": ["T", "F"],
        }
    )
    out = analyze_d05_sandbox(df)
    assert out["spatial_gradient_anomaly"].tolist() == [False, True]
    assert out.attrs["energy_measured"] is False and out.attrs["climate_zone"] != "Shenyang"


def test_d05_real_cached_file_replay_exact_alert_counts():
    """Real D-05 replay if cached locally: official SHA-256 and exact measured alert counts locked."""
    if not D05_CACHE_FILE.is_file():
        pytest.skip(
            "D-05 未自拉取至本地缓存（运行 fetch_greenhouse_sandbox_data.py 获取），逻辑测试已由受控输入覆盖"
        )
    df = load_d05_full_data(D05_CACHE_FILE)
    assert len(df) == 45832
    out = analyze_d05_sandbox(df)
    assert int(out["viol_low"].sum()) == 3
    assert int(out["viol_high"].sum()) == 1
    assert float(out["spatial_delta_abs"].median()) == 1.0
    assert float(out["spatial_delta_abs"].max()) == 24.0
    assert int(out["spatial_gradient_anomaly"].sum()) == 108
    assert out.attrs["energy_measured"] is False and out.attrs["climate_zone"] != "Shenyang"


def test_sandbox_manifest_and_hard_flags_three_way_consistency():
    """Manifest entries (part 1 of three-way) mirror code constants & checksums and forbid model use."""
    mf = json.loads((REPO_ROOT / "docs/data_sources.json").read_text(encoding="utf-8"))
    sb = [s for s in mf["sources"] if s.get("role") == "pipeline_sandbox"]
    assert len(sb) == 2
    by_id = {s["id"]: s for s in mf["sources"]}
    d03 = by_id["d03_koidra_agc2022_pipeline_sandbox"]
    d05 = by_id["d05_mendeley_54htxm94bv_pipeline_sandbox"]
    for item in (d03, d05):
        assert item["used_in_model"] is False
        assert item["energy_measured"] is False and item["model_values"]["energy_measured"] is False
        assert (
            item["climate_zone"] != "Shenyang"
            and item["model_values"]["climate_zone"] != "Shenyang"
        )
    assert d03["model_values"]["expected_sha256"] == D03_EXPECTED_SHA256
    assert d05["model_values"]["expected_sha256"] == D05_EXPECTED_SHA256
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "energy_measured=false" in readme and "climate_zone" in readme and "Shenyang" in readme


def test_sandbox_outputs_no_measured_energy_cost_or_carbon_columns():
    """Sandbox outputs never present proxy/interpolated values as measured kWh, cost or CO2 emissions."""
    df = pd.DataFrame(
        {
            "Tair": [20.0, 21.0, 22.0],
            "Rhair": [60.0, 61.0, 62.0],
            "CO2air": [700.0, 800.0, 900.0],
            "Tpipe": [30.0, 31.0, 32.0],
            "VentLee": [5.0, 5.0, 5.0],
            "VentWind": [5.0, 5.0, 5.0],
        }
    )
    out = build_d03_state_and_proxy(df)
    banned_exact = {"energy_kwh_measured", "cost_yuan", "carbon_kg", "heating_energy_measured_kwh"}
    assert not (banned_exact & set(out.columns))
    for col in out.columns:
        if col.startswith("u_heat"):
            assert "proxy" in col


def test_fetch_verifiers_fail_loudly_without_synthetic_substitution(tmp_path: Path):
    """Missing local files must raise FileNotFoundError pointing to fetch command, creating no files."""
    d03_dir = tmp_path / "empty_d03"
    d05_file = tmp_path / "missing_full.csv"
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    with pytest.raises(FileNotFoundError, match="fetch_greenhouse_sandbox_data.py"):
        verify_cached_d03(d03_dir)
    with pytest.raises(FileNotFoundError, match="fetch_greenhouse_sandbox_data.py"):
        verify_cached_d05(d05_file)
    after = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    assert before == after
