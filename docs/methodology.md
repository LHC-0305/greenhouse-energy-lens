# 方法论文档：合成机理、模型定义、评估口径与边界

本文档逐条对应 `greenhouse_lens/` 中的实际代码。所有数值默认参数以 `greenhouse_lens/config.py`、`greenhouse_lens/data/generator.py`、`greenhouse_lens/analytics/anomaly.py`、`greenhouse_lens/analytics/attribution.py` 和 `greenhouse_lens/alerts/service.py` 为准；如果后续修改代码参数，请同步更新本文与 README 中的数字并重跑基准脚本。

---

## 1. 合成数据模拟器（`data/generator.py`）

### 1.1 定位声明

模拟器是**物理启发的教学/演示用简化模型**，不是计算流体力学（CFD）模型，不模拟复杂辐射角系数、作物蒸腾显热潜热完整耦合、多层覆盖材料传热系数时变或设备部分负荷性能曲线（PLR）。它没有被任何真实温室实测数据标定过。

所有能耗均为**电表侧等效电量**（单位：时段 kWh；逐小时序列中数值上等于平均功率 kW）：

- 采暖等效性能系数假设：`HEAT_PUMP_COP = 2.6`（恒定值，不随室外温度变化——真实空气源热泵 COP 随室外温度降低而下降，这是本模拟器的一项简化局限）。
- 制冷等效性能系数假设：`COOLING_COP = 3.1`。
- 不包含燃煤、燃气锅炉或生物质锅炉的直接燃料热耗。

### 1.2 气象驱动合成公式

记面积缩放因子 $s = A / 1000$（$A$ 为温室面积 $\mathrm{m}^2$，默认 1000），小时索引 $i \in \{0,\dots,24d-1\}$，钟点 $h_i$。随机种子 `seed` 驱动独立的 `numpy.random.default_rng(seed)`，保证同参数结果逐位可复现。

1. **室外温度**（均值回复噪声 + 日周期正弦 + 5.3 天锋面周期）：
   $$T_{\text{out}}(i) = \mu_{\text{season}} + A_{\text{diur}} \sin\!\left(\frac{2\pi(h_i - 9)}{24}\right) + 2.1 \sin\!\left(\frac{2\pi i}{24 \times 5.3} + \phi\right) + \varepsilon_{\text{AR1}}$$
   其中 AR(1) 过程定义为 $\varepsilon_k = \rho \varepsilon_{k-1} + \eta_k,\ \eta_k \sim \mathcal{N}(0, \sigma^2)$，室外温度取 $\rho = 0.86, \sigma = 0.42$。
2. **太阳辐射**：日照时段 $(h_i \in [\text{sunrise}, \text{sunset}))$ 内采用非对称偏态钟形曲线 $\sin^{1.35}(\pi \cdot \text{phase})$；云量因子为 $\rho=0.94$ 的 AR(1) 过程并截断到 $[0.35, 1.06]$，另有每行 1.2% 概率触发突云事件使云量因子乘以 0.55；夜间辐射严格为 0，非负截断上限 $1150\ \mathrm{W/m^2}$。
3. **风速**：$1.7 + 0.7|\sin(\cdot)| + \text{Gamma}(1.8, 0.55) + 0.25\cdot\text{AR(1)}$，截断到 $[0.2, 12.0]\ \mathrm{m/s}$。
4. **目标温度设定**：白天 $06 \le h < 18$ 取预设日间设定值，其余时段取夜间设定值；每天 06:00 和 18:00 各有一次阶跃切换。
5. **计划补光排程**：`lighting_schedule` 为 0/1 标志，按季节预设时段窗口给出（例如冬季 06–10 与 16–20 时）。注意：计划标志是**排程输入**，不是实测功率。
6. **通风开度**（正常控制行为）：
   $$\text{vent}_i = \text{clip}\Big(\text{base}_{\text{day/night}} + 3.0\max\big(0, T_{\text{out}} - (T_{\text{target}} - 1.5)\big) + 2.5\frac{\text{solar}_i}{500} + \mathcal{N}(0, 3^2),\ 3,\ 68\Big)$$
   正常状态下通风开度上界被限制在 68%，低于硬规则高通风阈值 75%——这是正常控制策略的设定，因此正常时段不会触发高通风硬规则。

### 1.3 一阶热惯性与热泵电耗

单位面积（按 1000 m² 归一）等效传热系数与太阳得热：

$$UA_i = 2.3 + 0.28 \cdot v_i + 0.028 \cdot \text{vent}_i \quad [\mathrm{kW/K}]$$
$$Q_{\text{solar,eff}} = 0.085 \cdot \text{solar}_i \quad [\mathrm{kW}]$$

自由浮动温度 $T_{\text{free}} = T_{\text{out}} + Q_{\text{solar,eff}} / UA_i$，温差缺口 $g = T_{\text{free}} - T_{\text{target}}$：

- 若 $g < -0.8$（偏冷）：$T_{\text{desired}} = T_{\text{target}} - \min(1.15, 0.045|g|)$（允许存在最多约 1.15°C 的正常稳态偏差，模拟非理想控制精度）。
- 若 $g > 1.2$（偏热）：$T_{\text{desired}} = T_{\text{target}} + \min(1.2, 0.04g)$。
- 其余：$T_{\text{desired}} = T_{\text{free}}$。

一阶热惯性更新：

$$T_{\text{in}}(i) = 0.45\,T_{\text{in}}(i-1) + 0.55\,T_{\text{desired}}(i) + \mathcal{N}(0, 0.16^2)$$

围护结构净热负荷与分项电耗：

$$Q_{\text{hvac,thermal}} = UA_i (T_{\text{in}} - T_{\text{out}}) - Q_{\text{solar,eff}}$$
$$E_{\text{heat}} = \frac{\max(0, Q_{\text{hvac,thermal}} - 0.8) \cdot s}{2.6}, \qquad E_{\text{cool}} = \frac{\max(0, -Q_{\text{hvac,thermal}} - 1.0) \cdot s}{3.1}$$

其余 4 个分项（补光 `lighting_kw`、通风风机 $0.65 + 0.052 \cdot \text{vent}$、灌溉泵（9 时及强辐射 13 时浇水窗口）、除湿/控制及其他）加总后四舍五入到 3 位小数，写入 `energy_total_kwh`。因此**六个分项之和与总电量的最大浮点偏差为机器精度（约 $10^{-14}$）**。

### 1.4 六类异常注入与已知局限

在时长 ≥7 天的序列中，系统跳过预热段（下界约 `max(48, n//14)`）并划分为不重叠的时间分箱，每类异常在各自分箱内选择得分最高的起始时刻（例如补光未关优先选非计划时段、通风异常优先选寒冷夜间、夜间基础负荷优先选 0 点），默认每次模拟注入：

| 类型代码 | 中文名 | 默认持续小时 | 注入物理/数据表现 |
| --- | --- | ---: | --- |
| `lighting_left_on` | 非计划补光 | 5 | `lighting_kw` 拉到额定功率约 96%–103%，补光分项同步增加，室内温度小幅 +0.7°C |
| `vent_stuck_open` | 通风异常开启 | 6 | 通风开度改为 88%–96%，按室外-室内温差计算额外传热负荷并按 COP 折算电耗增量，室温朝室外方向偏移（最多 −2.6 / +2.4°C），湿度与 CO₂ 相应下降 |
| `meter_flatline` | 表计读数恒值 | 6 | 总电量冻结在前一小时读数，6 个分项按原占比缩放并保持分项之和严格等于冻结总量（保证表计冻结时分项报表仍自洽） |
| `hvac_overrun` | 温控回路异常过冲 | 7 | 冷/温和场景给采暖分项加 19–27 kWh·s（室温 +2.5°C）；炎热夏季（预设室外均值 ≥20°C）给制冷分项加 16–23 kWh·s（室温 −2.5°C） |
| `night_base_load` | 夜间基础负荷偏高 | 7 | `energy_other_kwh` 增加 9.5–13.5 kWh·s（小幅持续正残差，无硬规则可匹配） |
| `power_surge` | 短时异常功率冲击 | 4 | `energy_other_kwh` 增加 32–48 kWh·s（短时大幅电耗跳升，室温变化不明显） |

每次注入后同步重算 `energy_total_kwh = sum(6 分项)`，并标记 `synthetic_anomaly_flag=1` 和 `synthetic_anomaly_type`。

**重要方法局限（必须在讲解时交代）**：
- 异常片段的位置、幅度与持续时间由生成器事先设定，属于**已知合成机制下的分布内测试**。它适合验证代码逻辑、阈值量级和方法间互补关系，不能替代真实温室故障标注数据集上的盲测。
- `night_base_load` 在夏季强降温电耗背景下信噪比偏低，这是夏季默认融合召回率（0.743）低于冬季（0.914）的主要原因之一。

---

## 2. 派生特征与防泄漏白名单（`data/features.py`、`config.py`）

`add_derived_features` 在按时间排序后的副本上计算：

- `temp_deviation_c = indoor_temp_c - target_temp_c`
- `setpoint_change_age_h`：距上一次目标温度发生变化（或序列起点）所经历的小时数，首行记为 0 起算。用于区分“刚切换设定后的正常热惯性追赶”与“稳态下的异常偏离”。
- `heating_degree_hour = max(0, T_heat_base - outdoor_temp_c)`（默认 $T_{\text{heat\_base}}=18^\circ\mathrm{C}$）
- `cooling_degree_hour = max(0, outdoor_temp_c - T_cool_base)`（默认 $T_{\text{cool\_base}}=24^\circ\mathrm{C}$）
- `hour_sin = sin(2π(hour + minute/60)/24)`，`hour_cos = cos(2π(hour + minute/60)/24)`，`hour_of_day`，`date`
- 外部数据缺 `lighting_schedule` 时，`schedule_from_clock` 用固定规则 `06–10` 与 `16–20` 推导并披露警告。

三组显式特征白名单（代码中构造特征矩阵前调用断言检查）：

| 用途 | 常量名 | 包含字段 | 明确排除的字段与原因 |
| --- | --- | --- | --- |
| Ridge 驱动归因 | `DRIVER_FEATURES`（9 列） | 采暖度时、制冷度时、太阳辐射、风速、目标温度、通风开度、计划补光时段、`hour_sin`、`hour_cos` | **排除 `indoor_temp_c`**（它本身是 HVAC 耗电作用后的结果，属于后验变量，放入会产生反向因果“伪解释力”）；**排除 6 个 `energy_*` 分项与 `energy_total_kwh`**（与目标同义/恒等）；排除全部合成真值列 |
| 异常期望基线 HGB | `EXPECTED_BASELINE_FEATURES`（8 列） | 采暖度时、制冷度时、太阳辐射、风速、目标温度、计划补光时段、`hour_sin`、`hour_cos` | **故意排除 `ventilation_rate_pct`**：若基线包含当前实测通风开度，通风异常开启会抬高模型预测的正常期望电耗，导致“实际 − 期望”残差缩小，把热损失自己掩盖掉 |
| 孤立森林 | `ANOMALY_IF_FEATURES`（9 列） | `energy_total_kwh`、**`residual_kwh`**、室温偏差、室外温度、太阳辐射、通风开度、补光功率、`hour_sin`、`hour_cos` | 排除全部 `synthetic_anomaly_*` 真值列与 6 个分项电耗（保证单总表场景也能跑，且不重复共线） |

特征白名单防泄漏由单元测试直接断言：`test_attribution_and_kpis.py` 与 `test_anomaly_and_alerts.py`。

---

## 3. 异常检测（`analytics/anomaly.py`）

入口：`run_anomaly_detection(df, config: DetectorConfig, thresholds: RuleThresholds) -> DetectionResult`。要求至少 24 行数据。

### 3.1 第一路：领域规则阈值（`rule_flag`）

`RuleThresholds` 默认值与 UI 可调范围：

| 规则条件 | 默认参数（`RuleThresholds`） | UI 可调范围 |
| --- | --- | --- |
| 非计划时段补光功率偏高 | `is_lighting_schedule < 0.5` 且 `lighting_kw > 8.0 × (area_m2/1000)` kW | 阈值强度 `1–40` kW/1000m² |
| 高通风伴随不利室外温差与室温偏离 | `vent ≥ 75%` 且 `abs(outdoor_temp_c - target_temp_c) ≥ 4°C` 且 `abs(temp_deviation_c) ≥ 1.2°C` 且过了缓冲期 | 通风开度阈值 `50–100%`（其余固定） |
| 过设定切换缓冲期后室温偏差过大 | `setpoint_change_age_h ≥ 2.0` 且 `abs(temp_deviation_c) ≥ 2.0°C` | 室温偏差阈值 `1.0–5.0°C`；缓冲小时 `0.0–6.0h` |

三路规则逻辑取并集得到 `rule_flag`；`rule_score` 为触发规则的截断强度分（触发起点 0.55，最高 1.0，未触发 0.0），`rule_reasons` 用中文记录具体触发原因与数值。

**为什么要加 2 小时设定缓冲期**：开发初期未加缓冲时，每天 06:00 目标温度从 16°C 阶跃至 20°C，室内一阶热惯性使室温爬升滞后，正常升温阶段也会持续触发 `abs(temp_dev) > 2°C`。在冬季预设上规则法一度出现大量正常小时误报（精确率仅约 0.23）。加入 `setpoint_change_age_h ≥ 2.0` 缓冲后，三个季节预设正常时段的规则法误报均降为 0。这是“先理解被控对象物理过程，再定阈值”的典型例子，而不是靠提高阈值掩盖误报。

### 3.2 第二路：稳健期望残差与表计恒值（`residual_flag`）

1. **期望基线模型**：
   - 模型：`HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.06, max_iter=220, max_depth=4, min_samples_leaf=30, l2_regularization=2.0, random_state=config.random_state)`。
   - 输入：仅 `EXPECTED_BASELINE_FEATURES`（外生天气/设定/排程）。
   - 目标：`energy_total_kwh`。
   - 拟合方式：在当前全量序列上拟合（无监督基线建模，不读取标签；因此严格来说异常时段也参与了基线拟合，这是无监督重构误差的常见设定，存在轻微异常稀释效应——这是已知边界，不宣称是在线严格无泄漏预测）。`loss="absolute_error"` 使中位数型损失对少数极端异常尖峰不如平方损失敏感。
2. **稳健中心与全局尺度**：
   - 残差 $r_i = y_i - \hat{y}_i$。
   - 局部中心：残差序列**先右移 1 小时（`shift(1)`）**再做 168 小时滚动中位数（`min_periods=48`），即前 48 小时冷启动期不用局部中心计算 `robust_z`，避免用包含当前点的窗口把自己中心化掉。
   - 全局稳健尺度：$\text{scale}_{\text{MAD}} = 1.4826 \cdot \operatorname{median}(|r - \operatorname{median}(r)|)$。
   - 分母保护：$\text{denom} = \max(\text{scale}_{\text{MAD}},\ 0.03 \cdot \operatorname{median}(y),\ 0.5)$。这一条是为修复开发中过渡季出现的“局部窗口残差方差极小导致 `z = (r - med_local)/local_std` 爆炸、正常小时大量误报”的问题——固定全局 MAD 尺度加下限后，过渡季残差单独误报仍反映非线性基线局限，但融合后可控。
   - `robust_z = (r - roll_med_shifted) / denom`（窗口未就绪处为 0 且 `valid_window=False`）。
3. **表计恒值检查（`flatline_flag`）**：连续 `flatline_window_hours=3` 小时内电量标准差 `≤ 0.05 kWh`，且同期室外温度极差 `≥ 0.25°C`（室外在变而电表纹丝不动，排除夜间极稳态正常巧合）。注意恒值判定要求窗口内 3 个点均非缺失且室外有波动；恒值时段内 `energy_total_kwh` 本身不大，仅靠残差正负不一定抓得到，必须单列。
4. 判定：`residual_flag = (abs(robust_z) >= residual_z_threshold [默认 3.5] & valid_window) | flatline_flag`。`residual_score` 将 `abs(robust_z) / (2*z_threshold)` 截断到 `[0,1]`，恒值时至少给 0.88。

### 3.3 第三路：孤立森林（`isolation_flag`）

- 模型：`IsolationForest(n_estimators=200, contamination=contamination [默认 0.04], random_state=42, n_jobs=1)`。`n_jobs=1` 避免并发争抢，拟合过程置于 `threadpool_limits(limits=2)` 上下文内。
- 特征：`ANOMALY_IF_FEATURES`（含 `residual_kwh`）。如果特征含缺失（外部数据已经过校验通常无缺失）用列中位数填补。
- 判异：`iso.predict(x_if) == -1`。`contamination` 控制孤立森林的预期异常比例上界，因此**调大污染率会直接增加标记小时数**，UI 滑块明确提示该含义。
- 连续分：`decision_function` 越负越异常，映射为 $s = \frac{1}{1 + \exp(14 \cdot \text{decision\_function})} \in (0,1)$，异常越明显越接近 1。

### 3.4 投票融合与强度分

设三票指示变量 $v_1=\text{rule\_flag},\ v_2=\text{residual\_flag},\ v_3=\text{isolation\_flag}$，`vote_count = v1 + v2 + v3 ∈ {0,1,2,3}`：

- `vote`（默认，至少 2 票）：`anomaly_flag = vote_count >= 2`，均衡优先。
- `any`（至少 1 票）：`vote_count >= 1`，追求高召回、容忍更多误报。
- `all`（3 票全中）：`vote_count >= 3`，追求高精确倾向。

综合强度分：
$$\text{anomaly\_score} = \operatorname{clip}\!\left(0.5\cdot\frac{\text{vote\_count}}{3} + 0.5\cdot\frac{s_{\text{rule}} + s_{\text{res}} + s_{\text{iso}}}{3},\ 0,\ 1\right)$$

数学上立即有票数标记小时单调性：`flag_hours(any) >= flag_hours(vote) >= flag_hours(all)`（已有单元测试保证）。

### 3.5 事后评分口径与外部数据行为

`DetectionResult.has_ground_truth` 仅在**同时满足**以下条件时为 `True`：
1. `is_synthetic` 列存在且全为 `True`；
2. `synthetic_anomaly_flag` 与 `synthetic_anomaly_type` 两列都在结果表中。

评分发生在**所有模型拟合、预测与融合完成之后**：用 `synthetic_anomaly_flag == 1` 计算小时级 TP/FP/FN、Precision、Recall、F1，并按 `synthetic_anomaly_type` 计算各注入类型在各方法下的召回率（`type_metrics`）。

- **真值列绝不进入特征白名单**；单元测试通过把标签全部反转后重跑，验证四个 flag 数组逐位完全相同、仅事后 Precision/Recall 改变。
- **外部 CSV**（`is_synthetic` 被强制 `False`）或未带标签的合成导出文件：`has_ground_truth=False`，`metrics` 中 `tp/fp/fn/precision/recall/f1` 填 `NaN`（**不是 0**），`type_metrics` 为空表，界面只展示检出小时数与分布，避免用户把“0 精确率”误读为模型失效或把无标签检出数当作精确率。

---

## 4. 驱动因素归因（`analytics/attribution.py`）

入口：`fit_driver_attribution(df, heating_balance_temp=18.0, cooling_balance_temp=24.0, test_fraction=0.2, seed=42)`。要求 `len(df) >= 96` 且 `0.1 <= test_fraction <= 0.35`。

### 4.1 模型与时间切分评估

模型管道：`Pipeline([StandardScaler(), Ridge(alpha=4.0)])`，特征 `driver_frame`（9 个 `DRIVER_FEATURES`），目标 `energy_total_kwh`。

**非因果口径声明**：Ridge 归因属于统计相关的相关性分解，**非因果识别（非因果推断）**。系数反映的是在现有特征共线结构与数据分布下的边际统计关联，不能直接解释为“单独改变某个驱动因子必然导致的物理因果变化量”。

- 按**时间顺序**切分：$n_{\text{test}} = \min(\max(24, \lfloor n \cdot \text{test\_fraction}\rfloor),\ n - 48)$，前 $n - n_{\text{test}}$ 行为训练集，后 $n_{\text{test}}$ 行为测试集。保证测试集每一行的时间戳都晚于训练集最大时间戳（单元测试断言）。
- 训练集内部用 `TimeSeriesSplit(n_splits=5)` 计算 5 折验证 MAE，报告均值与标准差（`cv_mae_mean_kwh`, `cv_mae_std_kwh`）。
- 在训练集拟合评估模型 `eval_model`，预测训练与测试段，计算 `train_r2`、`test_r2`、`train_mae_kwh`、`test_mae_kwh`、`test_rmse_kwh`。
- **组别置换重要性**在测试集 `(x_test, y_test)` 上计算：基线为 `MAE(y_test, pred_test)`；对 `FEATURE_GROUPS` 中每个组重复 10 次（固定随机种子）随机打乱行顺序，计算打乱后 MAE 减去基线 MAE 的均值与标准差。
  - `hour_sin` 与 `hour_cos` 合并在同一组 `"日内未观测作息代理"`，**使用同一个行排列同时打乱两列**，否则正余弦相位关系被打乱会人为夸大重要性。
  - 注意：在特征相关时，置换后分布偏离联合分布可能产生偏大的重要性或负值（打乱后 MAE 反而下降），界面将负值如实展示。

### 4.2 全量重拟合与加性瀑布桥接

为便于用户查看完整时间段的可解释分解与情景响应，`AttributionResult.model` 与 `raw_coefficients`、`group_contributions` 在**全量序列**上重拟合 `final_model` 得到：

$$\hat{y}_{\text{std}} = \beta_{\text{std}}^\top x_{\text{std}} + b_{\text{std}}, \quad x_{\text{std}} = \frac{x - \mu}{s}$$
逆变换回原始量纲：
$$\text{coef}_{\text{raw}, j} = \frac{\beta_{\text{std},j}}{s_j}, \qquad \text{intercept}_{\text{raw}} = b_{\text{std}} - \sum_j \text{coef}_{\text{raw},j}\,\mu_j$$
于是原始特征下模型严格是线性的：$\hat{y}(x) = \text{intercept}_{\text{raw}} + \sum_j \text{coef}_{\text{raw},j} x_j$。

取参考向量 $x_{\text{ref}}$ 为各特征的全量中位数，参考预测 $\hat{y}_{\text{ref}} = \hat{y}(x_{\text{ref}})$，每个原始特征的逐小时贡献为 $c_j(i) = \text{coef}_{\text{raw},j}(x_j(i) - x_{\text{ref},j})$，按 `FEATURE_GROUPS`（8 组）求和得组贡献 $C_g(i)$。

对选定位置集合 $P$（单小时或某全天均值），瀑布桥接构造为：
1. 起点：`reference_prediction_kwh = mean` 参考预测（绝对柱）。
2. 依次加 8 个组贡献均值 $\overline{C_g}_P$（relative 柱）。由线性可加性严格有：
   $$\hat{y}_{\text{ref}} + \sum_g \overline{C_g}_P = \overline{\hat{y}}_P \quad (\text{模型预测均值})$$
3. 单列 `residual_mean_kwh = mean(y_P) - mean(pred_P)`（未解释残差均值，relative 柱）。
4. 终点：`actual_mean_kwh`（实际观测均值，total 柱）。

因此桥接两端恒等式误差为机器浮点精度（实测 `0.0 / -0.0`），未解释残差从不隐藏或强行归零。

### 4.3 反事实情景推演（`simulate_counterfactual`）

`ScenarioDelta` 字段（全部保持其他模型特征不变）：

| 参数 | 含义与边界处理 |
| --- | --- |
| `outdoor_temp_delta_c` | 室外温度整体加减 °C（影响采暖/制冷度时） |
| `solar_multiplier` | 太阳辐射乘数，修改后截断到 `[0, 1200]` W/m² |
| `wind_speed_delta_ms` | 风速增减 m/s，修改后截断到 `[0, 20]` m/s |
| `target_temp_delta_c` | 目标温度设定整体加减 °C（直接改变 `target_temp_c` 特征本身；采暖/制冷度时由室外温度与平衡温度计算，不随设定温度改变） |
| `ventilation_delta_pct` | 通风开度加减百分点，截断到 `[0, 100]` |
| `lighting_mode` | `"keep"`（保持原排程）/ `"off"`（计划补光标志置 0）/ `"on"`（置 1）；其他值抛 `ValueError` |

计算方式：$\Delta \hat{y}_i = \hat{y}_{\text{model}}(x_{\text{new},i}) - \hat{y}_{\text{model}}(x_{\text{base},i})$，汇总给出平均每小时变化 `delta_mean_kwh_per_hour`、窗口累计变化 `delta_total_kwh_over_window`、相对模型基线的百分比 `delta_pct_vs_model_baseline`。

**OOD（越出训练范围）检测**：用全量拟合输入特征 `DRIVER_FEATURES` 的最小值与最大值作为参照区间，只要某行任一特征越出 `[train_min, train_max]`，该行 `outside_training_range=True`，`ood_row_share_pct` 给出越界行占比，`ood_by_feature` 按越界比例降序列出每个特征的原始区间与情景区间。

**边界说明**：Ridge 是全局线性模型，外推是线性的；它不模拟室内热平衡闭环、不计算室温会因设定或辐射改变而如何反馈变化，也不模拟设备容量上限（例如热泵最大制热量约束）。因此结果标签为“模型条件响应推演”，不能当作“把热泵调到某温度现场一定省多少电”的节能承诺。

---

## 5. 预警事件与处置流转（`alerts/service.py`）

### 5.1 事件分组（`group_alert_events`）

- 输入为 `DetectionResult.data`（含 `anomaly_flag` 等），函数内部先 `reset_index(drop=True)`。
- 对所有 `anomaly_flag=True` 的小时按时间戳排序，相邻两条标记时间间隔超过 `max(1 + merge_gap_hours, 1)` 小时即切分新事件（`merge_gap_hours=0` 只合并严格连续的 1 小时间隔小时；UI 允许 `0–3` 小时）。
- 每条事件记录：
  - `start_time = 首标记小时时间戳`，`end_time = 末标记小时时间戳 + 1h`（左闭右开区间）。
  - `span_hours`：首末时间差小时数 + 1（跨度小时）；`flagged_hours`：窗口内实际被标记的小时行数（有间隔合并时 `flagged_hours ≤ duration_hours`）。
  - `start_pos` / `end_pos`：在全量重置索引序列中的**首尾标记行位置索引**（包含端点），供图表与回放定位。注意在 `merge_gap_hours > 0` 时，`start_pos..end_pos` 之间可能夹有未标记的间隔小时。
  - 稳定 ID：按时间顺序分配 `AL-YYYYMMDD-NNN`（日期为事件起始日期，`NNN` 为当天全局时间序编号）。注意同一日期内若合并参数变化导致序号含义变化，ID 只对同一 `events` 表内引用稳定；表格默认按 `risk_index` 降序、`start_time` 升序排列，而 ID 本身不随风险排序改变。

### 5.2 风险指数与严重度（非概率）

$$\text{risk\_index} = 100 \times \Big[0.45 \cdot \text{peak\_score} + 0.25 \cdot \min\!\Big(1, \frac{\text{excess\_total}}{\text{scale\_ref} \cdot \text{span\_hours}}\Big) + 0.20 \cdot \min\!\Big(1, \frac{\text{span\_hours}}{8}\Big) + 0.10 \cdot \min\!\Big(1, \frac{\max|\Delta T|}{3}\Big)\Big]$$

其中：
- `peak_score` 为事件内最大 `anomaly_score`（∈[0,1]）；
- `excess_total` 为事件内标记小时 `max(0, energy_total_kwh - expected_energy_kwh)` 之和（kWh）；
- 参考尺度 `scale_hours_ref = max(10.0, 30.0 * area_m2 / 1000.0)`（kWh/h 尺度参考，面积越大参照负荷越高）；
- 权重 0.45 / 0.25 / 0.20 / 0.10 和上限截断均为**公开的启发式工程设定**，未使用真实故障损失数据拟合。

等级映射：`risk_index >= 70` 为 `严重`，`>= 50` 为 `高`，`>= 30` 为 `中`，其余为 `低`。

### 5.3 启发式事件类型分类与证据

按优先级 `if/elif` 依次判定（`scale = max(area_m2/1000, 0.05)`）：

1. 事件内 `flatline_flag` 占比 `≥ 50%` → **表计读数恒值**；
2. 非计划时段且 `lighting_kw > 8.0 * scale` 的小时占比 `≥ 50%` → **非计划补光**；
3. 通风开度 `≥ 75%` 占比 `≥ 50%` 且过缓冲期后平均绝对室温偏差 `≥ 1.0°C` → **通风异常开启**；
4. 过缓冲期后平均绝对室温偏差 `≥ 1.5°C` → **温控偏离设定**（再细分偏高/偏低）；
5. 夜间（`hour ≥ 22` 或 `hour ≤ 6`）小时占比 `≥ 50%` 且平均正残差 `> 0` → **基础负荷偏高**；
6. 其余 → **异常能耗波动**。

证据与建议均由代码字符串模板从该窗口真实统计量生成，并固定追加两条口径：`最高融合强度分与最大票数`、`建议仅用于人工巡检排序，不直接下发任何控制指令`。

### 5.4 会话内处置状态（非持久化）

- 合法状态集合 `ALERT_STATUSES = ["待确认", "跟进中", "已关闭"]`；非法状态在 `apply_alert_update` 中抛 `ValueError`。
- 纯函数设计：`ensure_alert_records` 只补齐缺失记录、不覆盖已有修改；`apply_alert_update` 深拷贝各条记录再更新 `status / owner / note / updated_at`，输入字典不变；`owner` 和 `note` 做首尾空白 strip；`merge_records_into_events` 合并到展示表；`records_audit_table` 生成按更新时间降序排列的台账。
- 前端存储位置：`st.session_state["alert_records"]`。刷新浏览器页面会话仍在，但关闭/重置 Streamlit 会话或服务重启后**全部清空**（界面明确提示）。
- **跨数据集隔离**：`app.py` 用 `dataset_key` 标识底层数据源——合成数据为 `synthetic|{preset}|{days}|{area}|{seed}`，外部 CSV 为 `external|<上传文件完整 sha256>`。`dataset_key` 一旦变化，自动重置 `alert_records = {}` 并清除已选事件缓存键，防止把 A 数据的处置记录误挂到 B 数据上。

---

## 6. 展示时段筛选与模型全量拟合的关系（`ui/context.py`）

左侧日期选择器（`analysis_date_range`）只过滤 `ctx.display_df`（用于图表展示、事件列表过滤、选定区间内的 KPI 展示），而异常检测与归因模型默认在全量 `raw_source` 上拟合以保证样本量。当用户改变底层数据的时间边界（`min_date, max_date` 变化）时，`app.py` 弹出旧的 `analysis_date_range` 控件状态并重新设为完整新范围，避免换数据后筛选器停留在旧日期导致空白页。

`ctx.positions_in_full(frame)` 通过时间戳把当前筛选片段映射回全量检测结果的整数位置索引，供归因瀑布图正确选取 `group_contributions.iloc[pos]`，不会因展示时段切片造成索引错位。

---

## 7. KPI 与碳排放估算边界（`analytics/kpis.py`）

- `total_energy_kwh = sum(energy_total_kwh)`，`mean_hourly_kwh`、`peak_hourly_kwh` 直接统计。
- `energy_intensity_kwh_m2 = total_energy_kwh / max(area_m2, 1e-6)`：外部数据面积取用户在边栏填写值（默认 1000 m²，范围 50–100000），若用户填写面积与实际温室不符，面积强度随之偏差。
- `carbon_tonnes_estimate = total_energy_kwh * carbon_factor_kg_per_kwh / 1000`：默认排放因子 `0.55 kgCO₂/kWh` 只是演示假设，不是特定年份、特定省份的官方电网平均排放因子；正式报告引用时必须替换为有出处的年度区域电网因子并注明来源年份。
- `comfort_share_pct`：`|indoor_temp_c - target_temp_c| <= comfort_band_c`（默认 `2.0°C`）的小时占比。因为分母是设定值偏差而非作物特定最适生长区间，称为“相对设定偏差带内占比”更严谨。
- `estimated_excess_kwh`：当前展示行内所有 `anomaly_flag=True` 小时的 `max(0, energy - expected_energy)` 之和。它是“相对无监督基线的正残差加总”，**不是经过基线校准和气象归一后的可核证节能量**。

---

## 8. 复现基准与实测结果链接

运行以下命令可在当前机器重新计算全部基准表格并覆盖 `docs/benchmarks.md`：

```bash
python scripts/evaluate_demo.py --md-out docs/benchmarks.md
```

脚本内部对每个季节预设（`winter` / `transition` / `summer`）执行 `generate_synthetic_data(preset, days=45, area_m2=1000, seed=42)`，运行默认 `DetectorConfig(strategy="vote")` 异常检测、`fit_driver_attribution` 归因与 `ScenarioDelta(outdoor_temp_delta_c=-5.0)` 情景推演，并打印 Python / scikit-learn / pandas 版本。已生成的结果表见 [`benchmarks.md`](benchmarks.md)，README 第 5 节给出了关键摘录与不确定性解释。

如需导出本次基准的原始 JSON 方便写报告或做图表：

```bash
python scripts/evaluate_demo.py --json-out data/generated/benchmark_latest.json
```
（`data/generated/` 已在 `.gitignore` 中忽略，不会误入提交。）
