# 数据字典（自动生成）

> 本文件由 `python scripts/generate_data.py --dictionary-only --dictionary-out docs/data_dictionary.md` 生成。
> 所有内置数值均为合成演示数据（`is_synthetic=True`），不代表任何真实温室实测。

| 字段名 | 中文名称 | 单位 | 提供要求 | 口径说明 |
| --- | --- | --- | --- | --- |
| `timestamp` | 时间戳 | YYYY-MM-DD HH:MM | 是 | 逐小时时段起点；该小时能耗以 kWh 计 |
| `outdoor_temp_c` | 室外温度 | °C | 是 | 室外空气干球温度 |
| `indoor_temp_c` | 室内温度 | °C | 是 | 室内代表性测点空气温度（合成） |
| `target_temp_c` | 目标温度 | °C | 是 | 昼夜分时温度设定值 |
| `solar_radiation_wm2` | 太阳辐射 | W/m² | 是 | 水平面总辐射强度（合成晴空加云衰减） |
| `wind_speed_ms` | 风速 | m/s | 否 | 室外风速；缺失时默认 1.5 m/s 并给出警告 |
| `outdoor_humidity_pct` | 室外相对湿度 | % | 否 | 室外相对湿度；缺失时默认 65% |
| `indoor_humidity_pct` | 室内相对湿度 | % | 否 | 室内相对湿度；缺失时默认 65% |
| `co2_ppm` | 室内 CO₂ 浓度 | ppm | 否 | 仅展示，不进入归因与异常模型 |
| `ventilation_rate_pct` | 通风开度 | % | 是 | 0–100 百分比，不是 0–1 小数 |
| `lighting_schedule` | 计划补光标志 | 0/1 | 否 | 计划排程而非实测功率；外部数据缺失时按时钟推导 |
| `lighting_kw` | 补光实测功率 | kW | 是 | 时段平均功率；与计划标志分离以识别未按计划开启 |
| `irrigation_l_m2` | 灌溉水量 | L/m² | 否 | 时段灌溉量；缺失时默认 0 |
| `energy_total_kwh` | 总耗电量 | kWh | 是 | 时段电表侧总电量，非负；不含燃气等直接燃料热耗 |
| `energy_heating_kwh` | 采暖等效电耗 | kWh | 整组可选 | 6 个分项列必须同时提供且总和等于总电量，否则整组不提供 |
| `energy_cooling_kwh` | 制冷等效电耗 | kWh | 整组可选 | 6 个分项列必须同时提供且总和等于总电量，否则整组不提供 |
| `energy_lighting_kwh` | 补光耗电 | kWh | 整组可选 | 6 个分项列必须同时提供且总和等于总电量，否则整组不提供 |
| `energy_ventilation_kwh` | 通风与环流风机 | kWh | 整组可选 | 6 个分项列必须同时提供且总和等于总电量，否则整组不提供 |
| `energy_irrigation_kwh` | 灌溉泵耗电 | kWh | 整组可选 | 6 个分项列必须同时提供且总和等于总电量，否则整组不提供 |
| `energy_other_kwh` | 除湿/控制及其他 | kWh | 整组可选 | 6 个分项列必须同时提供且总和等于总电量，否则整组不提供 |
| `is_synthetic` | 合成数据标记 | bool | 内置列 | 内置合成数据恒为 True；外部导入强制为 False |
| `synthetic_anomaly_flag` | 合成注入标签 | 0/1 | 仅内置 | 仅用于事后评分，严禁作为模型输入；外部导入时剥离 |
| `synthetic_anomaly_type` | 合成注入类型 | 类别 | 仅内置 | 仅用于合成数据分类召回评估；外部导入时剥离 |

## 模型特征白名单与边界

- 合成数据始终带有 `is_synthetic=True` 与 `synthetic_anomaly_*` 事后真值标签。
- 外部 CSV 导入时强制剥离 `synthetic_anomaly_*`，强制 `is_synthetic=False`，绝不把外部数据当真值合成数据评分。
- 采暖/制冷电耗采用等效电量口径：`HEAT_PUMP_COP=2.6`，`COOLING_COP=3.1`（不含燃气直接燃料热耗）。
- 六个分项列：`energy_heating_kwh, energy_cooling_kwh, energy_lighting_kwh, energy_ventilation_kwh, energy_irrigation_kwh, energy_other_kwh`。
