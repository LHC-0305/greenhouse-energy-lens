"""HDD/CDD 气象归一化基线与节能归因（IPMVP Option C 统计回归思路，纯 numpy/pandas）。

方法边界与假设（写入 README 同源披露）：
1. 模型为逐小时线性度日回归：E_t = α + β_H·HDD_t + β_C·CDD_t + Σ δ_h·D_{h,t} + η·W_t + ε_t，
   其中 HDD_t = max(0, T_heat − T_out,t)、CDD_t = max(0, T_out,t − T_cool)（单位 °C，乘以小时电耗
   kWh 后斜率单位为 kWh/(°C·h)）；可选 23 个小时虚拟变量与周末哑变量用于吸收固定排程。
2. 基线模型只在基线期 A 上最小二乘拟合，绝不把报告期 B 的能耗用于拟合（防止改造后节能被全量
   截距吸收）；报告期重放只把 B 的实测平均 HDD/CDD 代入基线模型，排程项固定在基线期平均水平。
3. 严格对账桥（日均能耗 kWh/day，节能为正）：
   朴素节能 Saving_naive = 气象归一化节能 Saving_norm + 气象效应贡献 Weather_effect。
   本模块属于统计相关性归一化，不自动证明因果；温度超出基线温度包络的小时占比单独披露为外推风险。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DegreeDaySpec:
    """度日模型参数。

    Attributes:
        heating_base_c: 采暖平衡温度 T_heat（°C），室外温度低于该值计采暖度日 HDD。
        cooling_base_c: 制冷平衡温度 T_cool（°C），室外温度高于该值计制冷度日 CDD。
        add_schedule_controls: 是否加入 23 个小时虚拟变量（以 0 时为基准）与周末哑变量。
        min_rows: 每个时段（基线期或报告期）清洗后所需最少小时样本数。
    """

    heating_base_c: float = 18.0
    cooling_base_c: float = 24.0
    add_schedule_controls: bool = True
    min_rows: int = 72

    def __post_init__(self) -> None:
        """校验采暖基温严格低于制冷基温，防止 HDD 与 CDD 同小时重叠导致不可识别。"""
        if not self.heating_base_c < self.cooling_base_c:
            raise ValueError(
                f"采暖平衡温度 ({self.heating_base_c}) 必须严格低于制冷平衡温度 ({self.cooling_base_c})"
            )
        if int(self.min_rows) < 24:
            raise ValueError(f"min_rows 至少为 24 小时，当前为 {self.min_rows}")


@dataclass
class WeatherBaselineModel:
    """基线期 OLS 度日模型与诊断信息（含原始量纲回归系数与训练温度范围）。"""

    spec: DegreeDaySpec
    feature_names: tuple[str, ...]
    beta: np.ndarray
    n_train: int
    train_start: str
    train_end: str
    r2_train: float
    rmse_train_kwh: float
    resid_mean_kwh: float
    base_nonweather_mean_kwh: float
    mean_hdd_train: float
    mean_cdd_train: float
    temp_min_train: float
    temp_max_train: float
    hdd_active_share_train: float
    cdd_active_share_train: float
    design_rank: int
    design_cols: int
    warnings: tuple[str, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        """导出可 JSON 序列化的模型摘要（不暴露 numpy 数组）。"""
        d = asdict(self)
        d["beta"] = [float(v) for v in self.beta]
        d["spec"] = asdict(self.spec)
        return d


def compute_degree_hours(
    outdoor_temp_c: Any, spec: DegreeDaySpec | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """计算逐小时采暖/制冷度时（单位 °C·h 温度差，小时求和后除以 24 即度日 °C·day）。

    Args:
        outdoor_temp_c: 室外干球温度序列（°C）。
        spec: 度日参数，缺省使用 18°C / 24°C。

    Returns:
        (HDD, CDD) 两个一维 float64 数组。
    """
    spec = spec or DegreeDaySpec()
    t = np.asarray(outdoor_temp_c, dtype=np.float64)
    hdd = np.maximum(0.0, float(spec.heating_base_c) - t)
    cdd = np.maximum(0.0, t - float(spec.cooling_base_c))
    return hdd, cdd


def _design_matrix(
    timestamps: pd.Series, hdd: np.ndarray, cdd: np.ndarray, spec: DegreeDaySpec
) -> tuple[np.ndarray, tuple[str, ...]]:
    """按固定列顺序构造含截距、HDD、CDD 与可选排程控制的设计矩阵。"""
    ts = pd.to_datetime(timestamps)
    cols = [
        np.ones(len(ts), dtype=np.float64),
        np.asarray(hdd, dtype=np.float64),
        np.asarray(cdd, dtype=np.float64),
    ]
    names = ["intercept", "hdd", "cdd"]
    if spec.add_schedule_controls:
        hours = ts.dt.hour.to_numpy()
        for h in range(1, 24):
            cols.append((hours == h).astype(np.float64))
            names.append(f"hour_{h:02d}")
        cols.append((ts.dt.day_of_week.to_numpy() >= 5).astype(np.float64))
        names.append("is_weekend")
    return np.column_stack(cols), tuple(names)


def _clean_frame(df: pd.DataFrame, energy_col: str, temp_col: str) -> tuple[pd.DataFrame, int]:
    """检查必需列并丢弃温度或能耗缺失/非有限行，返回按时间升序 DataFrame 与丢弃行数。"""
    for col in ("timestamp", energy_col, temp_col):
        if col not in df.columns:
            raise ValueError(f"数据缺少必需列：{col}")
    work = df.loc[:, ["timestamp", energy_col, temp_col]].copy()
    work[energy_col] = pd.to_numeric(work[energy_col], errors="coerce")
    work[temp_col] = pd.to_numeric(work[temp_col], errors="coerce")
    n0 = len(work)
    valid = np.isfinite(work[energy_col].to_numpy(dtype=float, na_value=np.nan)) & np.isfinite(
        work[temp_col].to_numpy(dtype=float, na_value=np.nan)
    )
    work = work.loc[valid].sort_values("timestamp").reset_index(drop=True)
    return work, int(n0 - len(work))


def fit_weather_baseline(
    df: pd.DataFrame,
    spec: DegreeDaySpec | None = None,
    energy_col: str = "energy_total_kwh",
    temp_col: str = "outdoor_temp_c",
) -> WeatherBaselineModel:
    """仅用给定基线数据拟合闭式最小二乘 OLS 度日模型（np.linalg.lstsq，无外部依赖）。

    Args:
        df: 含 timestamp、outdoor_temp_c、energy_total_kwh 的基线期数据。
        spec: 度日与样本门槛参数。
        energy_col: 能耗列名（kWh/小时或统一时段电量）。
        temp_col: 室外温度列名（°C）。

    Returns:
        WeatherBaselineModel 拟合模型。
    """
    spec = spec or DegreeDaySpec()
    work, dropped = _clean_frame(df, energy_col, temp_col)
    if len(work) < int(spec.min_rows):
        raise ValueError(f"基线期有效样本 {len(work)} 行少于最少要求 {spec.min_rows} 行")
    hdd, cdd = compute_degree_hours(work[temp_col].to_numpy(), spec)
    x, names = _design_matrix(work["timestamp"], hdd, cdd, spec)
    y = work[energy_col].to_numpy(dtype=np.float64)
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    pred = x @ beta
    resid = y - pred
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    rmse = float(np.sqrt(np.mean(resid**2)))

    # 排程特征（第 4 列起）在基线期的平均预测贡献（不含截距，截距在第 0 列单独保留）
    if x.shape[1] > 3:
        sched_cols = x[:, 3:]
        sched_beta = beta[3:]
        base_nonweather = float(np.mean(sched_cols @ sched_beta))
    else:
        base_nonweather = 0.0

    temps = work[temp_col].to_numpy(dtype=float)
    warns: list[str] = []
    if dropped > 0:
        warns.append(f"基线期有 {dropped} 行温度或能耗缺失/非有限被剔除")
    if float(np.std(hdd)) < 1e-9:
        warns.append(
            "基线期采暖度时 HDD 近似零方差（全程高于采暖基温），采暖斜率未激活不可作物理解释"
        )
    if float(np.std(cdd)) < 1e-9:
        warns.append(
            "基线期制冷度时 CDD 近似零方差（全程低于制冷基温），制冷斜率未激活不可作物理解释"
        )
    if int(rank) < len(names):
        warns.append(
            f"设计矩阵秩 {rank} 小于列数 {len(names)}（排程与度日或常数列存在共线性），采用最小范数解"
        )

    return WeatherBaselineModel(
        spec=spec,
        feature_names=names,
        beta=np.asarray(beta, dtype=np.float64),
        n_train=int(len(work)),
        train_start=str(work["timestamp"].iloc[0]),
        train_end=str(work["timestamp"].iloc[-1]),
        r2_train=r2,
        rmse_train_kwh=rmse,
        resid_mean_kwh=float(np.mean(resid)),
        base_nonweather_mean_kwh=base_nonweather,
        mean_hdd_train=float(np.mean(hdd)),
        mean_cdd_train=float(np.mean(cdd)),
        temp_min_train=float(np.min(temps)),
        temp_max_train=float(np.max(temps)),
        hdd_active_share_train=float(np.mean(hdd > 0.0)),
        cdd_active_share_train=float(np.mean(cdd > 0.0)),
        design_rank=int(rank),
        design_cols=int(len(names)),
        warnings=tuple(warns),
    )


def predict_hourly(
    model: WeatherBaselineModel,
    df: pd.DataFrame,
    temp_override: Any | None = None,
    energy_col: str = "energy_total_kwh",
    temp_col: str = "outdoor_temp_c",
) -> np.ndarray:
    """用基线模型预测目标小时能耗；temp_override 可替换温度序列（长度须与 df 一致）。"""
    work, _ = _clean_frame(df, energy_col, temp_col)
    temps = (
        work[temp_col].to_numpy(dtype=float)
        if temp_override is None
        else np.asarray(temp_override, dtype=float)
    )
    if len(temps) != len(work):
        raise ValueError(f"temp_override 长度 {len(temps)} 与有效数据行数 {len(work)} 不一致")
    hdd, cdd = compute_degree_hours(temps, model.spec)
    x, names = _design_matrix(work["timestamp"], hdd, cdd, model.spec)
    if names != model.feature_names:
        raise ValueError("预测设计矩阵列与训练列不一致（请检查 add_schedule_controls 设置）")
    return x @ model.beta


def split_periods_by_fraction(
    df: pd.DataFrame, train_fraction: float = 0.5, spec: DegreeDaySpec | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按时间升序将数据切分为基线期 A 与报告期 B（按整数天切分避免排程分布畸变）。"""
    spec = spec or DegreeDaySpec()
    if not (0.2 <= float(train_fraction) <= 0.8):
        raise ValueError(f"train_fraction 须在 0.2–0.8 之间，当前为 {train_fraction}")
    work, _ = _clean_frame(df, "energy_total_kwh", "outdoor_temp_c")
    ts = pd.to_datetime(work["timestamp"])
    dates = ts.dt.normalize()
    uniq_days = np.sort(dates.unique())
    n_days = len(uniq_days)
    split_idx = max(1, min(n_days - 1, int(round(n_days * float(train_fraction)))))
    cut_date = uniq_days[split_idx]
    df_a = work.loc[dates < cut_date].reset_index(drop=True)
    df_b = work.loc[dates >= cut_date].reset_index(drop=True)
    if len(df_a) < spec.min_rows or len(df_b) < spec.min_rows:
        raise ValueError(
            f"切分后基线期 {len(df_a)} 行、报告期 {len(df_b)} 行，均须不少于 {spec.min_rows} 行"
        )
    return df_a, df_b


def split_periods_by_date(
    df: pd.DataFrame, split_date: str, spec: DegreeDaySpec | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按指定自然日日期（YYYY-MM-DD，含当日归报告期 B）切分基线期 A 与报告期 B。"""
    spec = spec or DegreeDaySpec()
    cut = pd.Timestamp(split_date)
    if pd.isna(cut):
        raise ValueError(f"非法切分日期：{split_date}")
    work, _ = _clean_frame(df, "energy_total_kwh", "outdoor_temp_c")
    ts = pd.to_datetime(work["timestamp"])
    df_a = work.loc[ts < cut].reset_index(drop=True)
    df_b = work.loc[ts >= cut].reset_index(drop=True)
    if len(df_a) < spec.min_rows or len(df_b) < spec.min_rows:
        raise ValueError(
            f"按 {split_date} 切分后基线期 {len(df_a)} 行、报告期 {len(df_b)} 行，均须不少于 {spec.min_rows} 行"
        )
    return df_a, df_b


def run_weather_normalization(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    spec: DegreeDaySpec | None = None,
    energy_col: str = "energy_total_kwh",
    temp_col: str = "outdoor_temp_c",
) -> dict[str, Any]:
    """训练基线期度日模型并在报告期气象上重放，返回严格对账的节能归因结果。

    核心对账恒等式（日均 kWh/day，节能为正）：
        saving_naive_kwh_per_day == saving_norm_kwh_per_day + weather_effect_kwh_per_day
    其中：
        saving_naive = mean(y_A)*24 − mean(y_B)*24；
        base_at_b_weather_daily = 24*(α + β_H·mean(HDD_B) + β_C·mean(CDD_B) + C_base_sched)；
        桥式气象余项 weather_saving = E_A_meas_daily − base_at_B_weather_daily（正数代表天气/时段
            相对基线期使基线预测能耗下降、帮忙省电的部分）；纯度日温度分量另以 pure_weather_saving 单列。
    """
    spec = spec or DegreeDaySpec()
    clean_a, drop_a = _clean_frame(df_a, energy_col, temp_col)
    clean_b, drop_b = _clean_frame(df_b, energy_col, temp_col)
    model = fit_weather_baseline(clean_a, spec, energy_col=energy_col, temp_col=temp_col)

    hdd_a, cdd_a = compute_degree_hours(clean_a[temp_col].to_numpy(dtype=float), spec)
    hdd_b, cdd_b = compute_degree_hours(clean_b[temp_col].to_numpy(dtype=float), spec)
    mean_hdd_b = float(np.mean(hdd_b))
    mean_cdd_b = float(np.mean(cdd_b))
    mean_hdd_a = float(np.mean(hdd_a))
    mean_cdd_a = float(np.mean(cdd_a))

    # 日均能耗（kWh/day）= 逐小时电耗均值 × 24（输入列约定为逐小时电量 kWh）。
    # IPMVP Option C 重放口径：直接用基线模型预测报告期 B 自身时间戳与自身气象上的逐时能耗，
    # 小时虚拟变量与周末哑变量在 B 内部逐时取值，故排程分布差异不会被人为错配到温度斜率上。
    e_a_meas_daily = float(np.mean(clean_a[energy_col].to_numpy(dtype=float))) * 24.0
    e_b_meas_daily = float(np.mean(clean_b[energy_col].to_numpy(dtype=float))) * 24.0
    pred_a_own = predict_hourly(model, clean_a, energy_col=energy_col, temp_col=temp_col)
    pred_b_own = predict_hourly(model, clean_b, energy_col=energy_col, temp_col=temp_col)
    base_at_b_weather_daily = float(np.mean(pred_b_own)) * 24.0
    base_at_a_weather_daily = float(np.mean(pred_a_own)) * 24.0

    saving_naive = e_a_meas_daily - e_b_meas_daily
    saving_norm = base_at_b_weather_daily - e_b_meas_daily
    # 桥式余项：weather_saving = E_A_meas − E_base_at_B，保证 Saving_naive = Saving_norm + weather_saving 精确成立
    weather_saving = e_a_meas_daily - base_at_b_weather_daily
    bridge_resid = saving_naive - (saving_norm + weather_saving)

    # 纯温度度日分量（不含排程时间分布变化）与排程平移诊断分量分解，便于单独解释
    pure_weather_saving = 24.0 * (
        float(model.beta[1]) * (mean_hdd_a - mean_hdd_b)
        + float(model.beta[2]) * (mean_cdd_a - mean_cdd_b)
    )
    sched_shift_daily = (
        weather_saving - pure_weather_saving - (e_a_meas_daily - base_at_a_weather_daily)
    )

    temps_b = clean_b[temp_col].to_numpy(dtype=float)
    extrap_share = float(
        np.mean((temps_b < model.temp_min_train) | (temps_b > model.temp_max_train))
    )

    warns = list(model.warnings)
    if drop_b > 0:
        warns.append(f"报告期有 {drop_b} 行温度或能耗缺失/非有限被剔除")
    if extrap_share > 0.10:
        warns.append(
            f"报告期有 {extrap_share * 100:.1f}% 小时室外温度超出基线温度包络，度日斜率存在外推风险"
        )

    # 主口径工程节能率：分子分母同处报告期 B 气象基线工况（节能率 = (E_base_at_B − E_B) / E_base_at_B），
    # 避免寒潮使 B 基线本身变大而扭曲节能率。另保留统一以 A 期实测日均能耗为分母的百分比桥供严格相加对账。
    saving_naive_pct = (
        (saving_naive / e_a_meas_daily * 100.0) if abs(e_a_meas_daily) > 1e-12 else 0.0
    )
    saving_norm_pct = (
        (saving_norm / base_at_b_weather_daily * 100.0)
        if abs(base_at_b_weather_daily) > 1e-12
        else 0.0
    )
    weather_saving_pct = (
        (weather_saving / e_a_meas_daily * 100.0) if abs(e_a_meas_daily) > 1e-12 else 0.0
    )
    saving_norm_pct_on_base_a = (
        (saving_norm / e_a_meas_daily * 100.0) if abs(e_a_meas_daily) > 1e-12 else 0.0
    )

    summary = {
        "spec": {
            "heating_base_c": float(spec.heating_base_c),
            "cooling_base_c": float(spec.cooling_base_c),
            "add_schedule_controls": bool(spec.add_schedule_controls),
            "min_rows": int(spec.min_rows),
        },
        "n_base_hours": int(len(clean_a)),
        "n_post_hours": int(len(clean_b)),
        "n_base_days": float(len(clean_a) / 24.0),
        "n_post_days": float(len(clean_b) / 24.0),
        "hdd_beta_kwh_per_deg_h": float(model.beta[1]),
        "cdd_beta_kwh_per_deg_h": float(model.beta[2]),
        "intercept_kwh": float(model.beta[0]),
        "r2_train": float(model.r2_train),
        "rmse_train_kwh": float(model.rmse_train_kwh),
        "resid_mean_kwh": float(model.resid_mean_kwh),
        "mean_hdd_base": mean_hdd_a,
        "mean_hdd_post": mean_hdd_b,
        "mean_cdd_base": mean_cdd_a,
        "mean_cdd_post": mean_cdd_b,
        "mean_temp_base_c": float(clean_a[temp_col].mean()),
        "mean_temp_post_c": float(clean_b[temp_col].mean()),
        "temp_min_base_c": float(model.temp_min_train),
        "temp_max_base_c": float(model.temp_max_train),
        "temp_extrapolation_post_share_pct": extrap_share * 100.0,
        "base_meas_kwh_per_day": e_a_meas_daily,
        "post_meas_kwh_per_day": e_b_meas_daily,
        "base_fit_at_a_weather_kwh_per_day": base_at_a_weather_daily,
        "base_replay_at_post_weather_kwh_per_day": base_at_b_weather_daily,
        "saving_naive_kwh_per_day": saving_naive,
        "saving_norm_kwh_per_day": saving_norm,
        "weather_saving_kwh_per_day": weather_saving,
        "saving_naive_pct": saving_naive_pct,
        "saving_norm_pct": saving_norm_pct,
        "weather_saving_pct_of_base_a": weather_saving_pct,
        "saving_norm_pct_on_base_a": saving_norm_pct_on_base_a,
        "pct_bridge_residual_on_base_a": float(
            saving_naive_pct - saving_norm_pct_on_base_a - weather_saving_pct
        ),
        "bridge_residual_kwh_per_day": float(bridge_resid),
        "pure_weather_saving_kwh_per_day": pure_weather_saving,
        "schedule_shift_diagnostic_kwh_per_day": sched_shift_daily,
        "warnings": warns,
    }
    return {"summary": summary, "model": model}


def make_synthetic_stress_case(
    case_key: str, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """构造已知真实节能率的半物理合成压力场景（合成演示数据，非田间实测）。

    三个场景刻意制造“朴素对比失真”：
    - no_saving_warm_winter：真实节能 0%，但报告期平均温度偏暖 +4.0°C（朴素对比误判为大幅节能）。
    - real_saving_cold_spell：真实节能 15%，但报告期遭遇寒潮平均偏冷 −4.0°C（朴素对比掩盖节能）。
    - real_saving_warm_spell：真实节能 10%，报告期同时偏暖 +4.0°C（朴素对比高估节能）。

    Returns:
        (df_a, df_b, meta) 其中 meta 记录显式注入的真实节能率 eta_true、温度平移与物理系数。
    """
    configs = {
        "no_saving_warm_winter": (0.0, 4.0, "无节能·暖冬假象（η_true=0%，B期偏暖+4°C）"),
        "real_saving_cold_spell": (0.15, -4.0, "真节能15%·寒潮掩盖（η_true=15%，B期偏冷−4°C）"),
        "real_saving_warm_spell": (0.10, 4.0, "真节能10%·暖冬高估（η_true=10%，B期偏暖+4°C）"),
    }
    if case_key not in configs:
        raise ValueError(f"未知合成场景 {case_key}，可选 {sorted(configs)}")
    eta_true, temp_shift, label = configs[case_key]
    rng = np.random.default_rng(seed)
    spec = DegreeDaySpec(
        heating_base_c=18.0, cooling_base_c=24.0, add_schedule_controls=True, min_rows=72
    )
    # 基线温度序列：典型冬春季 30 天，日均温度在 4–12°C 间季节上升并叠加日较差与天气扰动
    n_days = 30
    n = n_days * 24
    hours = np.arange(n, dtype=float)
    h = hours % 24.0
    day = hours // 24.0
    t_base = (
        7.0
        + 0.09 * day
        + 5.2 * np.sin(2.0 * np.pi * (h - 9.0) / 24.0)
        + rng.normal(0.0, 1.4, size=n)
    )
    # 报告期温度：与基线同分布形态但不同实现 + 指定冷暖平移
    t_post = (
        7.0
        + 0.09 * (day + 30.0) * 0.4
        + 5.2 * np.sin(2.0 * np.pi * (h - 9.0) / 24.0)
        + temp_shift
        + rng.normal(0.0, 1.4, size=n)
    )

    # 物理启发基线：固定基础电耗 + 采暖度日斜率（kWh/°C） + 补光排程（06–09, 17–20 时补光）
    # + 固定时段通风基线 + 正态测量噪声（σ=1.5 kWh）
    def build_frame(
        temp: np.ndarray, mult: float, start: str, extra_noise_seed: int
    ) -> pd.DataFrame:
        rr = np.random.default_rng(extra_noise_seed)
        hdd, cdd = compute_degree_hours(temp, spec)
        ts = pd.date_range(start=start, periods=n, freq="h")
        hr = ts.hour.to_numpy()
        light_kw = np.where(((hr >= 6) & (hr < 9)) | ((hr >= 17) & (hr < 20)), 45.0, 4.0)
        base_load = 28.0 + 4.6 * hdd + 2.2 * cdd + light_kw
        noise = rr.normal(0.0, 1.5, size=n)
        energy = np.maximum(1.0, mult * base_load + noise)
        return pd.DataFrame(
            {
                "timestamp": ts,
                "outdoor_temp_c": temp,
                "energy_total_kwh": energy,
            }
        )

    df_a = build_frame(t_base, 1.0, "2026-01-01 00:00:00", seed + 11)
    df_b = build_frame(t_post, 1.0 - eta_true, "2026-01-31 00:00:00", seed + 29)
    meta = {
        "case_key": case_key,
        "label": label,
        "eta_true": float(eta_true),
        "temp_shift_c": float(temp_shift),
        "seed": int(seed),
        "is_synthetic": True,
        "badge": "合成压力测试数据 · 非实测",
    }
    return df_a, df_b, meta


def load_open_meteo_hourly_weather(payload: dict[str, Any]) -> pd.DataFrame:
    """解析 Open-Meteo 历史气象 API 返回的逐小时 JSON，返回清洗后的温序列 DataFrame。

    Args:
        payload: Open-Meteo ``/v1/archive`` 响应字典，需含 ``hourly.time`` 与 ``hourly.temperature_2m``。

    Returns:
        含 ``timestamp``（本地朴素时间）与 ``outdoor_temp_c``（float64）两列、按时间严格逐小时间隔的 DataFrame。

    Raises:
        ValueError: 缺少字段、温度含缺失/非有限值、长度不一致或相邻时间步长不是 1 小时时抛出。
    """
    if (
        not isinstance(payload, dict)
        or "hourly" not in payload
        or not isinstance(payload["hourly"], dict)
    ):
        raise ValueError("Open-Meteo 数据必须包含 hourly 对象。")
    hourly = payload["hourly"]
    times = hourly.get("time")
    temps = hourly.get("temperature_2m")
    if not times or not temps or len(times) != len(temps):
        raise ValueError("hourly.time 与 hourly.temperature_2m 长度不一致或为空。")
    ts = pd.to_datetime(pd.Series(times, dtype=str), format="%Y-%m-%dT%H:%M")
    t_arr = np.asarray(temps, dtype=np.float64)
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("室外温度序列包含缺失或非有限值。")
    diffs = ts.diff().dropna()
    if not bool((diffs == pd.Timedelta(hours=1)).all()):
        raise ValueError("逐小时时间戳必须严格连续（相邻间隔 1 小时），存在断点。")
    return pd.DataFrame({"timestamp": ts, "outdoor_temp_c": t_arr})


def build_demo_greenhouse_load_from_weather(
    df: pd.DataFrame,
    retrofit_active: bool = False,
    k_heat: float = 6.5,
    k_cool: float = 2.5,
    heating_base_c: float = 18.0,
    cooling_base_c: float = 24.0,
    retrofit_loss_reduction_frac: float = 0.12,
    noise_seed: int = 202211,
    noise_phi: float = 0.55,
    noise_sigma_kwh: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """演示物理负荷模型（非实测温室电耗）：在公开真实室外气温上生成逐小时电耗。

    方程（每小时电耗 kWh）：
        det(t) = k_heat * m_eff * max(T_base - T_out, 0) + k_cool * max(T_out - T_cool, 0) + sched(h, weekday)
        其中 m_eff = (1 - retrofit_loss_reduction_frac)（改造后，retrofit_active=True）或 1.0（改造前）；
        sched(h, weekday) = (5.0 if 6<=hour<18 else 1.5) - 2.0*is_weekend（日间作业通风排程项）。
    实测模拟序列 = det(t) + AR(1) 运行扰动（``eps_t = phi*eps_{t-1} + sigma*z_t``，固定随机种子可逐位复现）。

    边界约定：仅围护结构采暖热损失系数受保温改造影响，排程负荷与制冷系数保持不变，因此给定报告期气象 B 下
    理论日均节能真值有精确闭式解 ``E_det_A_at_B - E_det_B_at_B = f * k_heat * mean(HDD_B) * 24``。

    Returns:
        ``(energy_kwh, deterministic_kwh)`` 两个等长 float64 一维数组。
    """
    if "timestamp" not in df.columns or "outdoor_temp_c" not in df.columns:
        raise ValueError("df 必须包含 timestamp 与 outdoor_temp_c 列。")
    if k_heat < 0 or k_cool < 0 or not (0.0 <= retrofit_loss_reduction_frac < 1.0):
        raise ValueError("k_heat/k_cool 必须非负，retrofit_loss_reduction_frac 必须在 [0, 1) 内。")
    if noise_phi < -1.0 or noise_phi >= 1.0 or noise_sigma_kwh < 0.0:
        raise ValueError("noise_phi 必须在 [-1, 1) 内，noise_sigma_kwh 必须非负。")
    ts = pd.to_datetime(df["timestamp"])
    t = df["outdoor_temp_c"].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(t)):
        raise ValueError("outdoor_temp_c 包含非有限值。")
    hours = ts.dt.hour.to_numpy()
    epoch_days = ts.to_numpy(dtype="datetime64[D]").astype(np.int64)
    is_weekend = (((epoch_days + 3) % 7) >= 5).astype(np.float64)
    hdd = np.maximum(0.0, heating_base_c - t)
    cdd = np.maximum(0.0, t - cooling_base_c)
    sched = np.where((hours >= 6) & (hours < 18), 5.0, 1.5) - 2.0 * is_weekend
    mult = (1.0 - retrofit_loss_reduction_frac) if retrofit_active else 1.0
    det = k_heat * mult * hdd + k_cool * cdd + sched

    rng = np.random.default_rng(int(noise_seed))
    z = rng.normal(0.0, 1.0, size=len(t))
    noise = np.zeros_like(t)
    prev = 0.0
    for i in range(len(t)):
        prev = noise_phi * prev + noise_sigma_kwh * z[i]
        noise[i] = prev
    return det + noise, det


def run_open_meteo_shenyang_case(
    weather_json_path: str | Path,
    retrofit_loss_reduction_frac: float = 0.12,
    k_heat: float = 6.5,
    k_cool: float = 2.5,
    season_a_start: str = "2022-11-01",
    season_a_end: str = "2023-03-31 23:00:00",
    season_b_start: str = "2023-11-01",
    season_b_end: str = "2024-03-31 23:00:00",
) -> dict[str, Any]:
    """基于公开 Open-Meteo 沈阳逐小时气温的采暖季 HDD/CDD 节能归因实证（零网络请求）。

    气象数据 100% 来自 Open-Meteo Historical Archive API（ERA5 再分析，CC BY 4.0，本地缓存 JSON）；
    负荷侧为明确标注的演示物理负荷模型（``build_demo_greenhouse_load_from_weather``），注入已知
    ``retrofit_loss_reduction_frac``（默认 12%）围护保温改造，检验：
    1) 真实气候年际差异（采暖期 HDD18 与室外均温差异）；
    2) 朴素未归一化同比节能估计（saving_naive）的偏差；
    3) 本项目度日归一化模型（run_weather_normalization）对理论真值的回收精度与桥式对账残差。
    """
    payload = json.loads(Path(weather_json_path).read_text(encoding="utf-8"))
    full = load_open_meteo_hourly_weather(payload)
    ts = full["timestamp"]
    a_mask = (ts >= pd.Timestamp(season_a_start)) & (ts <= pd.Timestamp(season_a_end))
    b_mask = (ts >= pd.Timestamp(season_b_start)) & (ts <= pd.Timestamp(season_b_end))
    df_a = full.loc[a_mask, ["timestamp", "outdoor_temp_c"]].reset_index(drop=True)
    df_b = full.loc[b_mask, ["timestamp", "outdoor_temp_c"]].reset_index(drop=True)
    if len(df_a) == 0 or len(df_b) == 0:
        raise ValueError("所选采暖期 A 或 B 在缓存气象数据中没有样本。")

    e_a, _ = build_demo_greenhouse_load_from_weather(
        df_a,
        retrofit_active=False,
        k_heat=k_heat,
        k_cool=k_cool,
        retrofit_loss_reduction_frac=retrofit_loss_reduction_frac,
        noise_seed=202211,
    )
    e_b, _ = build_demo_greenhouse_load_from_weather(
        df_b,
        retrofit_active=True,
        k_heat=k_heat,
        k_cool=k_cool,
        retrofit_loss_reduction_frac=retrofit_loss_reduction_frac,
        noise_seed=202311,
    )
    df_a["energy_total_kwh"] = e_a
    df_b["energy_total_kwh"] = e_b

    spec = DegreeDaySpec(
        heating_base_c=18.0, cooling_base_c=24.0, add_schedule_controls=True, min_rows=72
    )
    norm_res = run_weather_normalization(df_a, df_b, spec)
    s = norm_res["summary"]

    # Daily HDD in degC*day (sum of positive degree-hours / 24)
    hdd_h_a, _ = compute_degree_hours(df_a["outdoor_temp_c"].to_numpy(), spec)
    hdd_h_b, _ = compute_degree_hours(df_b["outdoor_temp_c"].to_numpy(), spec)
    hdd_a_cd = float(np.sum(hdd_h_a) / 24.0)
    hdd_b_cd = float(np.sum(hdd_h_b) / 24.0)
    n_days_a = len(df_a) / 24.0
    n_days_b = len(df_b) / 24.0

    # Theoretical daily saving at B's realized weather from exact deterministic baseline vs retrofit:
    # compute baseline at B weather without reusing noise by evaluating formula with retrofit_active=False/True noise off
    # via noise_sigma_kwh=0 on clean B frame so exact algebraic difference holds:
    _, det_base_at_b = build_demo_greenhouse_load_from_weather(
        df_b,
        retrofit_active=False,
        k_heat=k_heat,
        k_cool=k_cool,
        retrofit_loss_reduction_frac=retrofit_loss_reduction_frac,
        noise_seed=1,
        noise_sigma_kwh=0.0,
    )
    _, det_retro_at_b = build_demo_greenhouse_load_from_weather(
        df_b,
        retrofit_active=True,
        k_heat=k_heat,
        k_cool=k_cool,
        retrofit_loss_reduction_frac=retrofit_loss_reduction_frac,
        noise_seed=1,
        noise_sigma_kwh=0.0,
    )
    theory_daily = float(np.mean(det_base_at_b - det_retro_at_b) * 24.0)

    sn = float(s["saving_naive_kwh_per_day"])
    sr = float(s["saving_norm_kwh_per_day"])
    ws = float(s["weather_saving_kwh_per_day"])
    naive_err = sn - theory_daily
    norm_err = sr - theory_daily
    abs_factor = abs(naive_err) / abs(norm_err) if abs(norm_err) > 1e-12 else float("inf")

    return {
        "data_label": "气象为公开真实 ERA5 再分析（Open-Meteo，CC BY 4.0）；负荷为明确标注的演示物理负荷模型（非实测温室电耗）",
        "source_meta": {
            "source": "Open-Meteo Historical Archive API (ERA5)",
            "url": "https://archive-api.open-meteo.com/v1/archive?latitude=41.80&longitude=123.43&start_date=2022-10-15&end_date=2024-04-15&hourly=temperature_2m&timezone=Asia%2FShanghai",
            "license": "CC BY 4.0",
            "attribution": "Weather data by Open-Meteo.com (ERA5 reanalysis), CC BY 4.0",
            "latitude": 41.80,
            "longitude": 123.43,
        },
        "parameters": {
            "k_heat_kwh_per_deg_h": float(k_heat),
            "k_cool_kwh_per_deg_h": float(k_cool),
            "retrofit_loss_reduction_frac": float(retrofit_loss_reduction_frac),
            "heating_base_c": 18.0,
            "cooling_base_c": 24.0,
            "noise_phi": 0.55,
            "noise_sigma_kwh": 10.0,
            "season_a_range": [str(df_a["timestamp"].min()), str(df_a["timestamp"].max())],
            "season_b_range": [str(df_b["timestamp"].min()), str(df_b["timestamp"].max())],
        },
        "weather_facts": {
            "season_a_days": n_days_a,
            "season_b_days": n_days_b,
            "season_a_hours": int(len(df_a)),
            "season_b_hours": int(len(df_b)),
            "hdd18_a_c_day": hdd_a_cd,
            "hdd18_b_c_day": hdd_b_cd,
            "hdd18_diff_b_minus_a_c_day": hdd_b_cd - hdd_a_cd,
            "hdd18_diff_pct": (hdd_b_cd - hdd_a_cd) / hdd_a_cd * 100.0,
            "mean_temp_a_c": float(df_a["outdoor_temp_c"].mean()),
            "mean_temp_b_c": float(df_b["outdoor_temp_c"].mean()),
            "temp_min_a_c": float(df_a["outdoor_temp_c"].min()),
            "temp_min_b_c": float(df_b["outdoor_temp_c"].min()),
        },
        "attribution": {
            "theory_saving_kwh_per_day": theory_daily,
            "naive_saving_kwh_per_day": sn,
            "norm_saving_kwh_per_day": sr,
            "weather_effect_kwh_per_day": ws,
            "naive_abs_error_kwh_per_day": naive_err,
            "norm_abs_error_kwh_per_day": norm_err,
            "naive_rel_error_pct": naive_err / theory_daily * 100.0,
            "norm_rel_error_pct": norm_err / theory_daily * 100.0,
            "naive_saving_pct": float(s["saving_naive_pct"]),
            "norm_saving_pct": float(s["saving_norm_pct"]),
            "bridge_residual_kwh_per_day": float(s["bridge_residual_kwh_per_day"]),
            "abs_bias_reduction_factor": abs_factor,
            "r2_train": float(s["r2_train"]),
            "rmse_train_kwh": float(s["rmse_train_kwh"]),
            "hdd_beta_kwh_per_deg_h": float(s["hdd_beta_kwh_per_deg_h"]),
        },
        "daily_temperature_a_c": [
            round(float(v), 2)
            for v in df_a.groupby(df_a["timestamp"].dt.date)["outdoor_temp_c"].mean().tolist()
        ],
        "daily_temperature_b_c": [
            round(float(v), 2)
            for v in df_b.groupby(df_b["timestamp"].dt.date)["outdoor_temp_c"].mean().tolist()
        ],
        "summary_full": {k: v for k, v in s.items() if k != "spec"},
    }
