"""Project-wide constants, feature whitelists, labels and safety boundaries."""

from __future__ import annotations

APP_NAME = "Greenhouse Energy Lens"
APP_NAME_ZH = "温室能耗归因与异常预警平台"
APP_VERSION = "0.1.0"

SYNTHETIC_BADGE = "合成演示数据 · 非实测"
EXTERNAL_BADGE = "外部 CSV · 来源由导入者声明"

ENERGY_COMPONENT_COLUMNS: list[str] = [
    "energy_heating_kwh",
    "energy_cooling_kwh",
    "energy_lighting_kwh",
    "energy_ventilation_kwh",
    "energy_irrigation_kwh",
    "energy_other_kwh",
]

ENERGY_COMPONENT_LABELS: dict[str, str] = {
    "energy_heating_kwh": "采暖等效电耗",
    "energy_cooling_kwh": "制冷等效电耗",
    "energy_lighting_kwh": "补光耗电",
    "energy_ventilation_kwh": "通风与环流风机",
    "energy_irrigation_kwh": "灌溉泵耗电",
    "energy_other_kwh": "除湿/控制及其他",
}

REQUIRED_EXTERNAL_COLUMNS: list[str] = [
    "timestamp",
    "outdoor_temp_c",
    "indoor_temp_c",
    "target_temp_c",
    "solar_radiation_wm2",
    "ventilation_rate_pct",
    "lighting_kw",
    "energy_total_kwh",
]

GROUND_TRUTH_COLUMNS: tuple[str, ...] = (
    "synthetic_anomaly_flag",
    "synthetic_anomaly_type",
)

# Exogenous weather, setpoints and schedule proxies only. Indoor temperature and metered
# end-use components are intentionally excluded to avoid reverse-causality shortcuts.
DRIVER_FEATURES: list[str] = [
    "heating_degree_hour",
    "cooling_degree_hour",
    "solar_radiation_wm2",
    "wind_speed_ms",
    "target_temp_c",
    "ventilation_rate_pct",
    "is_lighting_schedule",
    "hour_sin",
    "hour_cos",
]

FEATURE_LABELS: dict[str, str] = {
    "heating_degree_hour": "采暖度时",
    "cooling_degree_hour": "制冷度时",
    "solar_radiation_wm2": "太阳辐射",
    "wind_speed_ms": "风速",
    "target_temp_c": "目标温度设定",
    "ventilation_rate_pct": "通风开度",
    "is_lighting_schedule": "计划补光时段",
    "hour_sin": "时刻正弦项",
    "hour_cos": "时刻余弦项",
}

FEATURE_UNITS: dict[str, str] = {
    "heating_degree_hour": "°C·h",
    "cooling_degree_hour": "°C·h",
    "solar_radiation_wm2": "W/m²",
    "wind_speed_ms": "m/s",
    "target_temp_c": "°C",
    "ventilation_rate_pct": "%",
    "is_lighting_schedule": "0/1",
    "hour_sin": "无量纲",
    "hour_cos": "无量纲",
}

# Groups permuted jointly and summed in linear attribution so cyclic proxies stay coherent.
FEATURE_GROUPS: dict[str, list[str]] = {
    "采暖度时": ["heating_degree_hour"],
    "制冷度时": ["cooling_degree_hour"],
    "太阳辐射": ["solar_radiation_wm2"],
    "风速": ["wind_speed_ms"],
    "目标温度设定": ["target_temp_c"],
    "通风运行状态": ["ventilation_rate_pct"],
    "计划补光时段": ["is_lighting_schedule"],
    "日内未观测作息代理": ["hour_sin", "hour_cos"],
}

# Exogenous weather and clock schedule only. Ventilation state is deliberately excluded
# from the anomaly expectation baseline so uncommanded ventilation cannot raise its own
# expected energy and mask its heat-loss signature.
EXPECTED_BASELINE_FEATURES: list[str] = [
    "heating_degree_hour",
    "cooling_degree_hour",
    "solar_radiation_wm2",
    "wind_speed_ms",
    "target_temp_c",
    "is_lighting_schedule",
    "hour_sin",
    "hour_cos",
]

# Observable variables plus weather/schedule-adjusted residual context.
ANOMALY_IF_FEATURES: list[str] = [
    "energy_total_kwh",
    "residual_kwh",
    "temp_deviation_c",
    "outdoor_temp_c",
    "solar_radiation_wm2",
    "ventilation_rate_pct",
    "lighting_kw",
    "hour_sin",
    "hour_cos",
]

ANOMALY_TYPE_LABELS: dict[str, str] = {
    "normal": "正常",
    "lighting_left_on": "非计划补光",
    "vent_stuck_open": "通风异常开启",
    "meter_flatline": "表计读数恒值",
    "hvac_overrun": "温控回路异常过冲",
    "night_base_load": "夜间基础负荷偏高",
    "power_surge": "短时异常功率冲击",
}

PRESET_CONFIGS: dict[str, dict[str, float | int | str]] = {
    "winter": {
        "label": "冬季供暖（育苗温室）",
        "start_date": "2026-01-10",
        "outdoor_mean_c": -3.0,
        "diurnal_amp_c": 6.0,
        "sunrise": 7,
        "sunset": 17,
        "solar_peak_wm2": 560.0,
        "target_day_c": 20.0,
        "target_night_c": 16.0,
        "light_start_end": ((6, 10), (16, 20)),
        "lighting_rated_kw_per_1000m2": 38.0,
        "base_vent_day_pct": 10.0,
        "base_vent_night_pct": 5.0,
    },
    "transition": {
        "label": "春秋过渡（育苗温室）",
        "start_date": "2026-04-10",
        "outdoor_mean_c": 13.0,
        "diurnal_amp_c": 7.0,
        "sunrise": 6,
        "sunset": 18,
        "solar_peak_wm2": 800.0,
        "target_day_c": 21.0,
        "target_night_c": 18.0,
        "light_start_end": ((7, 9), (17, 19)),
        "lighting_rated_kw_per_1000m2": 34.0,
        "base_vent_day_pct": 20.0,
        "base_vent_night_pct": 9.0,
    },
    "summer": {
        "label": "夏季降温（育苗温室）",
        "start_date": "2026-07-10",
        "outdoor_mean_c": 29.0,
        "diurnal_amp_c": 6.0,
        "sunrise": 5,
        "sunset": 19,
        "solar_peak_wm2": 960.0,
        "target_day_c": 26.0,
        "target_night_c": 23.0,
        "light_start_end": ((6, 8), (18, 20)),
        "lighting_rated_kw_per_1000m2": 30.0,
        "base_vent_day_pct": 45.0,
        "base_vent_night_pct": 20.0,
    },
}

PRESET_LABEL_TO_KEY: dict[str, str] = {
    str(cfg["label"]): key for key, cfg in PRESET_CONFIGS.items()
}

FUSION_STRATEGIES: dict[str, str] = {
    "vote": "至少 2 票（均衡，默认）",
    "any": "至少 1 票（高召回）",
    "all": "3 票全中（高精确倾向）",
}

FUSION_KEY_TO_LABEL: dict[str, str] = FUSION_STRATEGIES
FUSION_LABEL_TO_KEY: dict[str, str] = {v: k for k, v in FUSION_STRATEGIES.items()}

METHOD_COLUMNS: dict[str, str] = {
    "rule": "规则阈值",
    "residual": "稳健残差 MAD",
    "isolation": "孤立森林",
    "ensemble": "当前融合策略",
}

SEVERITY_ORDER: list[str] = ["低", "中", "高", "严重"]
ALERT_STATUSES: list[str] = ["待确认", "跟进中", "已关闭"]

DATA_DICTIONARY: list[dict[str, str]] = [
    {
        "column": "timestamp",
        "name": "时间戳",
        "unit": "YYYY-MM-DD HH:MM",
        "required": "是",
        "description": "逐小时时段起点；该小时能耗以 kWh 计",
    },
    {
        "column": "outdoor_temp_c",
        "name": "室外温度",
        "unit": "°C",
        "required": "是",
        "description": "室外空气干球温度",
    },
    {
        "column": "indoor_temp_c",
        "name": "室内温度",
        "unit": "°C",
        "required": "是",
        "description": "室内代表性测点空气温度（合成）",
    },
    {
        "column": "target_temp_c",
        "name": "目标温度",
        "unit": "°C",
        "required": "是",
        "description": "昼夜分时温度设定值",
    },
    {
        "column": "solar_radiation_wm2",
        "name": "太阳辐射",
        "unit": "W/m²",
        "required": "是",
        "description": "水平面总辐射强度（合成晴空加云衰减）",
    },
    {
        "column": "wind_speed_ms",
        "name": "风速",
        "unit": "m/s",
        "required": "否",
        "description": "室外风速；缺失时默认 1.5 m/s 并给出警告",
    },
    {
        "column": "outdoor_humidity_pct",
        "name": "室外相对湿度",
        "unit": "%",
        "required": "否",
        "description": "室外相对湿度；缺失时默认 65%",
    },
    {
        "column": "indoor_humidity_pct",
        "name": "室内相对湿度",
        "unit": "%",
        "required": "否",
        "description": "室内相对湿度；缺失时默认 65%",
    },
    {
        "column": "co2_ppm",
        "name": "室内 CO₂ 浓度",
        "unit": "ppm",
        "required": "否",
        "description": "仅展示，不进入归因与异常模型",
    },
    {
        "column": "ventilation_rate_pct",
        "name": "通风开度",
        "unit": "%",
        "required": "是",
        "description": "0–100 百分比，不是 0–1 小数",
    },
    {
        "column": "lighting_schedule",
        "name": "计划补光标志",
        "unit": "0/1",
        "required": "否",
        "description": "计划排程而非实测功率；外部数据缺失时按时钟推导",
    },
    {
        "column": "lighting_kw",
        "name": "补光实测功率",
        "unit": "kW",
        "required": "是",
        "description": "时段平均功率；与计划标志分离以识别未按计划开启",
    },
    {
        "column": "irrigation_l_m2",
        "name": "灌溉水量",
        "unit": "L/m²",
        "required": "否",
        "description": "时段灌溉量；缺失时默认 0",
    },
    {
        "column": "energy_total_kwh",
        "name": "总耗电量",
        "unit": "kWh",
        "required": "是",
        "description": "时段电表侧总电量，非负；不含燃气等直接燃料热耗",
    },
    *[
        {
            "column": col,
            "name": label,
            "unit": "kWh",
            "required": "整组可选",
            "description": "6 个分项列必须同时提供且总和等于总电量，否则整组不提供",
        }
        for col, label in ENERGY_COMPONENT_LABELS.items()
    ],
    {
        "column": "is_synthetic",
        "name": "合成数据标记",
        "unit": "bool",
        "required": "内置列",
        "description": "内置合成数据恒为 True；外部导入强制为 False",
    },
    {
        "column": "synthetic_anomaly_flag",
        "name": "合成注入标签",
        "unit": "0/1",
        "required": "仅内置",
        "description": "仅用于事后评分，严禁作为模型输入；外部导入时剥离",
    },
    {
        "column": "synthetic_anomaly_type",
        "name": "合成注入类型",
        "unit": "类别",
        "required": "仅内置",
        "description": "仅用于合成数据分类召回评估；外部导入时剥离",
    },
]
