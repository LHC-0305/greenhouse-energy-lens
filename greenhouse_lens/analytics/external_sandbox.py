"""Non-energy pipeline sandbox for external datasets D-03 (Koidra AGC2022) and D-05 (South Africa tunnel).

STRICT BOUNDARIES (enforced by code constants, manifest entries and tests):
- Both datasets carry role="pipeline_sandbox", used_in_model=False, energy_measured=False and a non-Shenyang
  climate_zone string. They are ONLY used for pipeline mechanics validation, NEVER for calibrating Shenyang
  winter heating baselines, peak-valley distributions or energy attribution coefficients.
- D-03 proxy heat input:
      u_heat_proxy_w_m2 = (Tpipe - Tair) * 5.0   [W/(m²·K) assumed conductance]
  This u_heat quantity is a PROXY value, NOT measured energy/heat consumption. There is NO measured heating
  power and NO measured CO2 mass flow. Outdoor CO2 is an ASSUMED value of 420 ppm (CO2_OUTDOOR_ASSUMED_PPM),
  not a sensor reading. Because Tpipe can be 0 when heating is off, u_heat proxy can be negative; such values
  are flagged via `heating_positive_flag` and must never be read as measured energy/cost/carbon emissions.
- D-05 measured data limitations:
  Only three-point temperature/humidity (DHT22) and fan/wet-wall boolean state are measured. There is NO heating
  measurement, NO CO2 measurement and NO measured light/radiation inside the tunnel. Companion Training/Test
  CSV files include outdoor solar radiation and ambient temperature sourced from MeteoBlue interpolation
  (not co-located measurements); this sandbox's primary replay uses only `Full Data Set.csv` measured columns.
  The raw `Date` column in `Full Data Set.csv` has anomalous calendar years (first row `1931/12/22`), so we do
  NOT rely on its calendar year: time progression is computed by row order and `Time` clock advance.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# Hard flags (code-constant lock; mirrored in manifest model_values and asserted in tests).
D03_SANDBOX_META = {
    "dataset_code": "D-03",
    "dataset_name": "AGC 第 3 届 / Koidra.AGC2022.1 加工版气候控制子集",
    "role": "pipeline_sandbox",
    "used_in_model": False,
    "energy_measured": False,
    "climate_zone": "Non_Shenyang_AGC2022_greenhouse_climate",
}

D05_SANDBOX_META = {
    "dataset_code": "D-05",
    "dataset_name": "南非东向温室拱棚温湿与风机迟滞序列（Mendeley 54htxm94bv.1 v1）",
    "role": "pipeline_sandbox",
    "used_in_model": False,
    "energy_measured": False,
    "climate_zone": "South_Africa_east_facing_tunnel_non_Shenyang",
}

# D-03 expected file SHA-256 checksums (verified against raw GitHub CEAOD/Data files on 2026-12-30).
D03_FILES = {
    "climate": "Reference/GreenhouseClimate.csv",
    "controls": "Reference/GreenhouseControls.csv",
    "weather": "weather.csv",
}
D03_EXPECTED_SHA256 = {
    "Reference/GreenhouseClimate.csv": "a58349fab639dae58064aaa0e143636399b5165471d15e866d4ce867f56b3abf",
    "Reference/GreenhouseControls.csv": "2ad2261352ceafd1998692b41e158cfd59a4f94ae2b60531f375a2dd99aafa47",
    "weather.csv": "cb60a6ec04a090e63759d5ed05292beee90e65470acc9f55e5e50932c7933358",
}
D03_DEFAULT_REL_DIR = "data/external/pipeline_sandbox/d03/GH_Lettuce/Koidra.AGC2022.1"

# D-05 v1 Full Data Set.csv checksum (identical to Mendeley public-api v1 official sha256_hash).
D05_FULL_FILENAME = "Full Data Set.csv"
D05_EXPECTED_SHA256 = "e4051527575af636c0e9be940ec6f8b084ed31743d1441371d69647455c4191a"
D05_DEFAULT_REL_PATH = f"data/external/pipeline_sandbox/d05/{D05_FULL_FILENAME}"

# Proxy / assumed constants (documented in README, manifest and code comments).
U_HEAT_PROXY_COEFF_W_M2K = 5.0
CO2_OUTDOOR_ASSUMED_PPM = 420.0
D05_HYSTERESIS_ON_C = 30.0
D05_HYSTERESIS_OFF_C = 22.0
D05_SPATIAL_GRADIENT_THRESHOLD_C = 8.0

# License evidence URLs (verified online 2026-12-30, recorded in manifest).
D03_LICENSE_URLS = [
    "https://github.com/CEAOD/Data/blob/main/GH_Lettuce/Koidra.AGC2022.1/LICENSE",
    "https://data.4tu.nl/datasets/21960932",
]
D05_LICENSE_URL = "http://creativecommons.org/licenses/by/4.0"


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 of a local file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_cached_d03(d03_root: Path) -> dict[str, str]:
    """Verify presence and SHA-256 of the three D-03 CSV files; raise loudly if missing/mismatched."""
    d03_root = Path(d03_root)
    out: dict[str, str] = {}
    missing = []
    for rel, expected_sha in D03_EXPECTED_SHA256.items():
        p = d03_root / rel
        if not p.is_file():
            missing.append(rel)
            continue
        actual = _sha256_file(p)
        if actual != expected_sha:
            raise ValueError(
                f"D-03 文件 {rel} SHA-256 不匹配：实得 {actual} != 期望 {expected_sha}"
            )
        out[rel] = actual
    if missing:
        raise FileNotFoundError(
            f"[D-03 BLOCKED] 本地缺少 D-03 文件 {missing}。请先自拉取："
            f"python scripts/fetch_greenhouse_sandbox_data.py --dataset d03 --out-dir data/external/pipeline_sandbox/d03 "
            f"（不使用合成数据顶替沙箱）。"
        )
    return out


def verify_cached_d05(csv_path: Path) -> str:
    """Verify local D-05 `Full Data Set.csv` SHA-256 against official v1 checksum."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"[D-05 BLOCKED] 本地缺少 {csv_path.name}。请先自拉取："
            f"python scripts/fetch_greenhouse_sandbox_data.py --dataset d05 --out-dir data/external/pipeline_sandbox/d05 "
            f"（不使用合成数据顶替沙箱）。"
        )
    actual = _sha256_file(csv_path)
    if actual != D05_EXPECTED_SHA256:
        raise ValueError(
            f"D-05 Full Data Set.csv SHA-256 不匹配：实得 {actual} != 期望 {D05_EXPECTED_SHA256}"
        )
    return actual


def strip_weather_columns(df_weather: pd.DataFrame) -> pd.DataFrame:
    """Strip trailing/leading whitespace from weather column names (fixes 'Tout ' and 'Pyrgeo ')."""
    out = df_weather.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out


def load_d03_files(d03_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load verified D-03 climate, controls and weather CSVs with parsed timestamps and stripped columns."""
    verify_cached_d03(d03_root)
    d03_root = Path(d03_root)
    clim = pd.read_csv(d03_root / D03_FILES["climate"])
    ctrl = pd.read_csv(d03_root / D03_FILES["controls"])
    wea = strip_weather_columns(pd.read_csv(d03_root / D03_FILES["weather"]))
    clim["dt"] = pd.to_datetime(clim["Date"], format="%m/%d/%Y %H:%M")
    ctrl["dt"] = pd.to_datetime(ctrl["Date"], format="%m/%d/%Y %H:%M")
    wea["dt"] = pd.to_datetime(wea["Date"], format="%m/%d/%Y %H:%M")
    return clim, ctrl, wea


def build_d03_state_and_proxy(clim: pd.DataFrame) -> pd.DataFrame:
    """Build D-03 temperature/RH/CO2 state-transition and anomaly test frame with u_heat PROXY column.

    PROXY WARNING: `u_heat_proxy_w_m2 = (Tpipe - Tair) * 5` is an assumed-conductance proxy, NOT measured
    heating energy; outdoor CO2 `420 ppm` is an assumed value, not measured. Do NOT read either as measured
    energy, cost or carbon emissions. Returned DataFrame carries `attrs['energy_measured'] = False`.
    """
    required = ["Tair", "Rhair", "CO2air", "Tpipe", "VentLee", "VentWind"]
    missing = [c for c in required if c not in clim.columns]
    if missing:
        raise ValueError(f"D-03 输入缺少必要列: {missing}")
    out = pd.DataFrame(index=clim.index)
    out["Tair"] = pd.to_numeric(clim["Tair"], errors="coerce")
    out["Rhair"] = pd.to_numeric(clim["Rhair"], errors="coerce")
    out["CO2air"] = pd.to_numeric(clim["CO2air"], errors="coerce")
    out["Tpipe"] = pd.to_numeric(clim["Tpipe"], errors="coerce")
    out["vent_lee_pct"] = pd.to_numeric(clim["VentLee"], errors="coerce")
    out["vent_wind_pct"] = pd.to_numeric(clim["VentWind"], errors="coerce")
    # Proxy heat input (assumed U*A coefficient 5 W/(m2 K)); NEVER measured energy.
    out["u_heat_proxy_w_m2"] = (out["Tpipe"] - out["Tair"]) * U_HEAT_PROXY_COEFF_W_M2K
    out["heating_positive_flag"] = out["Tpipe"] > out["Tair"]
    out["u_heat_positive_only_proxy_w_m2"] = out["u_heat_proxy_w_m2"].where(
        out["heating_positive_flag"], 0.0
    )
    # Assumed outdoor CO2 = 420 ppm (assumption, not a measured sensor reading).
    out["co2_outdoor_assumed_ppm"] = CO2_OUTDOOR_ASSUMED_PPM
    out["co2_delta_vs_assumed_ppm"] = out["CO2air"] - CO2_OUTDOOR_ASSUMED_PPM

    # State-transition pipeline check: 1-step observed state deltas of (Tair, Rhair, CO2air).
    out["dTair_1step"] = out["Tair"].shift(-1) - out["Tair"]
    out["dRhair_1step"] = out["Rhair"].shift(-1) - out["Rhair"]
    out["dCO2air_1step"] = out["CO2air"].shift(-1) - out["CO2air"]
    # Simple deterministic state-transition pipeline flags (no energy consumption totals).
    out["co2_vent_flush_anomaly"] = (out["vent_lee_pct"] > 50.0) & (out["dCO2air_1step"] > 150.0)
    out["temp_step_anomaly"] = out["dTair_1step"].abs() > 3.0
    out = out.iloc[:-1].copy()
    out.attrs["role"] = D03_SANDBOX_META["role"]
    out.attrs["energy_measured"] = D03_SANDBOX_META["energy_measured"]
    out.attrs["climate_zone"] = D03_SANDBOX_META["climate_zone"]
    out.attrs["co2_outdoor_is_assumption_ppm"] = CO2_OUTDOOR_ASSUMED_PPM
    out.attrs["proxy_notice"] = (
        "u_heat 为代理量，不得读作实测能耗/成本/碳排；室外 CO2 420 ppm 为假设值"
    )
    return out


def build_d05_relative_minutes(df: pd.DataFrame) -> pd.Series:
    """Compute monotonic relative minutes from row order and `Time` clock advance (ignores bad Date year)."""
    t_str = df["Time"].astype(str).str.strip()
    parts = t_str.str.split(":", expand=True).astype(int)
    seconds_of_day = parts[0] * 3600 + parts[1] * 60 + (parts[2] if parts.shape[1] > 2 else 0)
    rollovers = (seconds_of_day < seconds_of_day.shift(1)).fillna(False).astype(int).cumsum()
    rel_minutes = rollovers * 1440.0 + seconds_of_day / 60.0
    rel_minutes.index = df.index
    return rel_minutes - rel_minutes.iloc[0]


def load_d05_full_data(csv_path: Path) -> pd.DataFrame:
    """Load verified D-05 `Full Data Set.csv` and attach row-order relative-minute index metadata."""
    verify_cached_d05(csv_path)
    df = pd.read_csv(csv_path)
    df["rel_minutes"] = build_d05_relative_minutes(df)
    return df


def build_d05_hysteresis_expected(
    t_mid: pd.Series, on_c: float = D05_HYSTERESIS_ON_C, off_c: float = D05_HYSTERESIS_OFF_C
) -> pd.Series:
    """Reference 30 C ON / 22 C OFF hysteresis state machine starting OFF at row 0."""
    state = False
    states: list[bool] = []
    for val in pd.to_numeric(t_mid, errors="coerce").tolist():
        if not np.isfinite(val):
            states.append(state)
            continue
        if not state and val >= on_c:
            state = True
        elif state and val <= off_c:
            state = False
        states.append(state)
    return pd.Series(states, index=t_mid.index, dtype=bool)


def analyze_d05_sandbox(df: pd.DataFrame) -> pd.DataFrame:
    """D-05 spatial-gradient anomaly and actuator hysteresis alert pipeline (NO energy/cost/carbon)."""
    required = [
        "Temperature Front",
        "Temperature Middle",
        "Temperature Back",
        "Humidity Middle",
        "Fan/Wet Wall State",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"D-05 输入缺少必要列: {missing}")
    out = pd.DataFrame(index=df.index)
    out["t_front"] = pd.to_numeric(df["Temperature Front"], errors="coerce")
    out["t_mid"] = pd.to_numeric(df["Temperature Middle"], errors="coerce")
    out["t_back"] = pd.to_numeric(df["Temperature Back"], errors="coerce")
    out["rh_mid"] = pd.to_numeric(df["Humidity Middle"], errors="coerce")
    out["fan_on"] = df["Fan/Wet Wall State"].astype(str).str.strip().str.upper().eq("T")
    out["spatial_delta_abs"] = (out["t_front"] - out["t_back"]).abs()
    out["spatial_gradient_anomaly"] = out["spatial_delta_abs"] > D05_SPATIAL_GRADIENT_THRESHOLD_C
    out["expected_hysteresis_on"] = build_d05_hysteresis_expected(out["t_mid"]).to_numpy()
    # Limit exceedance alerts on observed actuator state vs 22-30 C band.
    out["viol_low"] = out["fan_on"] & (out["t_mid"] < D05_HYSTERESIS_OFF_C)
    out["viol_high"] = (~out["fan_on"]) & (out["t_mid"] > D05_HYSTERESIS_ON_C)
    out["sensor_zero_or_invalid"] = out["t_mid"] <= 0.0
    out.attrs["role"] = D05_SANDBOX_META["role"]
    out.attrs["energy_measured"] = D05_SANDBOX_META["energy_measured"]
    out.attrs["climate_zone"] = D05_SANDBOX_META["climate_zone"]
    out.attrs["meteoblue_interpolation_notice"] = (
        "Training/Test 室外辐射与气温来自 MeteoBlue 插值非拱棚同址实测；本沙箱不将注值作实测真值"
    )
    return out
