# Greenhouse Energy Lens · 温室能耗归因与异常预警演示平台

<!-- TECH_OVERVIEW_CARD_START -->
> **项目技术概览**：温室能耗归因、异常预警与 HDD/CDD 气象归一化节能剥离（把冷暖天气贡献与真实节能分开，含因果/变点诊断）。
> 纯软件决策工具，核心计算与 Streamlit 界面严格分离；内置负荷、能耗与室内环境序列为**合成/示例演示数据**，气象输入使用仓库已入库的真实 **ERA5 历史再分析气象数据**（非现场电表实测或真实出清），README 数字与 `docs/` JSON 快照和代码输出同源。

[![CI](https://github.com/LHC-0305/greenhouse-energy-lens/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LHC-0305/greenhouse-energy-lens/actions/workflows/ci.yml)

![Streamlit 中文交互界面实截（内置演示数据）](docs/images/ui_home_real.png)
<!-- TECH_OVERVIEW_CARD_END -->

一个**纯软件、净室（clean-room）开源演示平台**：用简化的物理启发模型在代码内实时生成温室能耗与室内环境时序，演示**能耗结构可视化 → 驱动因素统计归因 → 通用异常检测 → 预警事件分组与处置流转 → 反事实情景推演**的完整闭环。

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.50%2B-FF4B4B.svg)
![Clean-room](https://img.shields.io/badge/data-synthetic%20load%20%2B%20ERA5%20weather-0F766E.svg)

> **重要声明（请先阅读）**
> - 本仓库**不含任何温室实测能耗数据、真实电表数据或第三方受限数据**。内置负荷、能耗与室内环境序列由 `greenhouse_lens/data/generator.py` 中的简化热平衡方程与随机过程实时合成；**气象例外**：气象输入采用本地已入库的真实 **ERA5 再分析气象数据**（2022-10 至 2024-04 缓存及归一化模块），界面合成序列页面均显示 `合成演示数据 · 非实测` 横幅。
> - 本仓库**不包含任何第三方专有算法核心、内部经验参数或第三方私有代码**。全部方法均为公开通用的统计与机器学习算法（Ridge 回归、直方图梯度提升、孤立森林、滑动中位数与 MAD 稳健统计、投票融合）。
> - 本仓库**只做离线与交互式分析演示，不连接 PLC、传感器或现场控制器，不下发任何控制指令**。所有预警处置状态仅保存在当前浏览器会话内存中。
> - 所有合成指标仅用于验证代码与算法在该演示分布上的相对行为，**不能解释为现场实测性能或工程节能率承诺**。

---

## 1 分钟速览（技术概览）

**一句话定位**：把一栋温室连续运行的**电表电量、气象驱动与设备异常**串成一条可复算的离线分析流水线——KPI 核算与分项守恒对账 → Ridge 驱动因素加法归因（显式保留未解释残差）→ 三路通用异常检测投票预警 → 预警处置台账 → Excel / CSV / 离线 HTML 图文报告导出。全程在本地浏览器内存运行，不接 PLC、不做远程控制。

**核心公式与口径（与代码逐字对应）**：

| 模块 | 核心公式 / 规则 | 代码位置 |
|---|---|---|
| 分项电量守恒 | $E_{\mathrm{total}}(t) = \sum_{k=1}^{6} E_k(t)$（采暖、制冷、补光、通风、灌溉、其他；逐时闭合误差 $<10^{-9}$ kWh，浮点精度量级） | `data/generator.py` |
| 采暖/制冷度时 | $\mathrm{HDD}(t)=\max(0, T_{\mathrm{base,h}} - T_{\mathrm{out}}(t))$；$\mathrm{CDD}(t)=\max(0, T_{\mathrm{out}}(t) - T_{\mathrm{base,c}})$（默认平衡温度 18°C / 24°C，侧边栏可调） | `data/features.py` |
| 能耗与碳 KPI | 单位面积强度 $= E_{\mathrm{total}} / A\ (\mathrm{kWh/m^2})$；估算碳排放 $\mathrm{tCO_2} = E_{\mathrm{total}} \times \mathrm{EF}_{\mathrm{grid}} / 1000$（默认 0.55 kgCO₂/kWh 演示值，可调） | `analytics/kpis.py` |
| Ridge 归因与桥接 | $\hat{y}(t) = \beta_0 + \sum_j \beta_j(x_j(t)-\bar{x}_j)$；8 个驱动组贡献 $= \hat{y} - \bar{\hat{y}}_{\mathrm{ref}}$，恒等式：**参考预测 + 驱动组净效应 = 模型预测；模型预测 + 未解释残差 = 实际观测** | `analytics/attribution.py` |
| 稳健残差基线 | $r = E - E_{\mathrm{HGB}}$（外生特征 HGB 期望基线）；$z_{\mathrm{robust}} = (r - \mathrm{roll\_med}_{168h}(r,\ \mathrm{shift}=1)) / \max(1.4826\cdot\mathrm{MAD}(r),\ 0.03\cdot\mathrm{median}(y),\ 0.5)$，阈值 $|z|\ge 3.5$ 并叠加恒值规则（3h 标准差 $\le 0.05$ 且室外温差 $\ge 0.25°C$） | `analytics/anomaly.py` |
| 三路投票融合 | 规则阈值、稳健残差/恒值、上下文孤立森林三路上票：默认 `vote` 策略 **票数 $\ge 2$** 判异常；标记小时超额电量估计 $= \sum_{t\in\text{检出}} \max(0, E(t)-E_{\mathrm{HGB}}(t))$ | `analytics/anomaly.py` |

**默认基准真实运行关键数字（45 天 × 24 h = 1,080 h，seed=42，合成演示数据非实测）**：

- 能量守恒：冬季总电量 41,722.51 kWh，六个分项最大逐时闭合误差 **2.84e-14 kWh**（纯浮点舍入）。
- 异常检测：冬季融合 Precision **0.970** / Recall **0.914** / F1 **0.941**（1 个误报、3 个漏报，详见第 5 节 FP/FN 权衡）；过渡季单用残差法 FP=50，投票融合把 FP 压到 **9**，F1 从 0.608 提升到 **0.827**；夏季极端温和日召回率仅 **0.743**（本项目公开披露这一真实局限，不做隐藏筛选）。
- Ridge 驱动归因留出 Test R²：冬季 **0.939**、过渡季 **0.771**、夏季 **0.897**；外生特征白名单明确排除室内温度与分项电耗，防止“用结果解释结果”的反向因果捷径。
- 稳健性设计：导入外部 CSV 后自动剥离真值标签，只报告检出率与风险评分；样本少于 96 h 时自动跳过 Ridge 归因并保留告警提示，导出与报告模块随之降级而不崩溃。

**快速运行与离线验收**：

```bash
python -m pip install -r requirements.txt
streamlit run app.py
python3 scripts/verify_data_sources.py --check
pytest -q
python scripts/export_readme_figures.py --check   # 秒级离线核验本页全部基准数字与 4 张结果图
```

---

## English Summary

**Greenhouse Energy Lens** is an open-source, clean-room demonstration platform for greenhouse energy analytics and anomaly review, built with Python, Streamlit, scikit-learn and Plotly.

- **Synthetic load model + real ERA5 weather exception (explicitly labeled):** A deterministic, physically inspired simulator (`HEAT_PUMP_COP=2.6`, `COOLING_COP=3.1` electricity-equivalent assumptions) generates the main benchmark's indoor temperature, setpoints, lighting, ventilation and six end-use electricity components with an exact accounting identity. **Exception to 100% synthetic:** the weather-normalization and Shenyang case-study modules use cached **real ERA5 reanalysis meteorology** from Open-Meteo (`data/public/open_meteo_shenyang_hourly_2022_2024`, 13,176 hours, CC BY 4.0) to drive the **model-simulated (non-measured)** load model. **No field-measured greenhouse energy consumption, competition datasets, or proprietary competition algorithms/parameters are included.**
- **Five interactive views:** (1) Energy & environment overview and end-use accounting; (2) Interpretable Ridge driver attribution (chronological holdout evaluation + grouped permutation importance + additive waterfall with explicit unexplained residual) and counterfactual scenario exploration; (3) Generic anomaly detection (domain rules, robust residual/MAD + meter flatline check, Isolation Forest on observables plus residual context, transparent voting fusion); (4) Alert event grouping, heuristic risk ranking and session-local triage workflow; (5) Scenario simulation, strict CSV import validation, exports and data dictionary.
- **Strict provenance & leakage boundaries:** Synthetic ground-truth labels are read *only after* predictions to compute post-hoc metrics on synthetic datasets. External CSV uploads are stripped of label columns, forced to `is_synthetic=False`, and **never silently fall back to synthetic data** if validation fails. Evaluation metrics are reported as missing (`NaN`), never fabricated as zero, when ground truth is unavailable.
- **Reproducible engineering:** One-command startup scripts for Windows/macOS/Linux, Docker configuration, CLI data generator with SHA-256 metadata, unit and headless UI tests (`AppTest`), clean-room boundary tests, and GitHub Actions CI.

> Load/energy benchmarks in this repository are computed on **synthetic demo load data**; weather-normalization case studies additionally use **real public ERA5 meteorology** to drive the model-simulated load. Neither represents measured greenhouse field energy performance. MIT licensed.

---

## 1. 功能矩阵

| 视图 | 核心功能 | 使用的输入/方法 | 边界与限制（界面同步提示） |
| --- | --- | --- | --- |
| **01 运行总览** | 总电量/峰值/强度、估算碳排、温度舒适区间占比、分项构成与室外温度相关性、日能耗、典型日内曲线、多面板环境联动 | 分项计量会计恒等式（6 分项之和 = 总电量）、确定性统计汇总 | 无完整 6 分项列时自动隐藏分项构成并明确提示，不臆造分项；碳排因子默认 `0.55 kgCO₂/kWh` 为演示假设 |
| **02 能耗归因** | A. 分项计量构成核算；B. 驱动因素归因：时间后 20% 留出 R²/MAE、训练内 5 折时序 CV、留出集组别置换重要性、单小时/全天均值瀑布桥接、反事实情景推演 | Ridge（`alpha=4.0`）+ 标准化逆变换线性分解；8 组外生气象/设定/排程特征 | **是统计相关分解，非严格因果效应**；排除室内温度（后验结果）与分项电耗（与总电量恒等）；瀑布单列“未解释残差”保证桥接精确闭合 |
| **03 异常检测** | 规则阈值、稳健残差 MAD（含表计恒值）、孤立森林三路独立检测 + 三档投票融合；强度时序、方法重叠组合、分类召回热力图、全量小时明细导出 | 外生驱动 HGB 绝对误差期望基线（不含通风开度）+ 全局 MAD 尺度；IF 加入残差上下文；`vote`/`any`/`all` 融合 | 合成数据指标在预测后用真值标签**事后**计算；外部 CSV 无真值标签时显示检出量与分布，不伪造 Precision/Recall |
| **04 预警中心** | 连续异常小时聚合成事件（支持 0–3h 间隔合并）、启发式类型分类与证据链、风险指数排序、巡检建议、状态/跟进人/备注表单、当前筛选与处置台账导出、事件上下文回放 | `risk_index` 启发式加权（0–100）、`ensure_alert_records` / `apply_alert_update` | 风险指数**不是故障发生概率**；处置记录**仅当前会话有效、不写数据库**；换数据集（种子/文件哈希变化）自动清空处置记录防串单 |
| **05 情景推演与数据** | 外生变量扰动情景模拟、越出训练范围（OOD）比例提示、外部 CSV 上传与逐条清洗报告、48 行可回传样例、数据字典与源数据导出 | `simulate_counterfactual`（模型条件响应差）、`validate_and_prepare_external_csv` | 情景推演不模拟完整闭环控制反馈；通风开度本身是反馈控制变量，解释需谨慎；模型输入不变量保持固定 |

---

## 2. 一键运行（任选一种）

环境要求：**Python ≥ 3.11**（开发验证版本：Python 3.11.9）。全新克隆仓库**不需要任何本地数据文件**即可启动。

### 方式 A：一键脚本（自动创建 `.venv` 并按 `requirements.txt` 哈希增量安装依赖）

- **Windows（双击或终端运行）**
  ```powershell
  # 双击根目录 start.bat，或在 PowerShell 中执行：
  powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_windows.ps1
  # 可选参数：-Port 8502（改端口）、-NoBrowser（不自动打开浏览器）、-ForceInstall（强制重装依赖）
  ```
- **macOS / Linux**
  ```bash
  chmod +x start.sh scripts/start_unix.sh
  ./start.sh                 # 默认端口 8501，自动打开浏览器
  ./start.sh --port 8502 --no-browser
  ```

脚本启动后访问终端显示的地址（默认 `http://localhost:8501`）。按 `Ctrl+C` 停止服务。若修改了 `requirements.txt`，下次启动脚本会因 SHA-256 哈希不一致自动重新安装依赖。

### 方式 B：手动命令行

```bash
# Windows PowerShell 示例（macOS/Linux 用 python3.11 -m venv .venv 与 source .venv/bin/activate）
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 以下两种入口任选其一
python -m streamlit run app.py
# 或
python run_app.py
```

### 方式 C：Docker（适用于已安装并启动 Docker Engine / Docker Desktop 的环境）

```bash
docker build -t greenhouse-energy-lens:0.1.0 .
docker run --rm -p 8501:8501 greenhouse-energy-lens:0.1.0
# 健康检查端点：http://127.0.0.1:8501/_stcore/health
```

镜像基于 `python:3.11-slim`，以非 root 用户 `appuser`（uid 10001）运行，内置容器 `HEALTHCHECK`。

---

## 3. 合成数据与外部 CSV 规则

### 3.1 内置合成数据（默认）

- 3 个季节预设：**冬季供暖**（默认起始 2026-01-10，室外均值 −3°C，昼夜设定 20/16°C）、**春秋过渡**（起始 2026-04-10，室外均值 13°C，昼夜设定 21/18°C）、**夏季降温**（起始 2026-07-10，室外均值 29°C，昼夜设定 26/23°C）。
- UI 可调参数：模拟天数（14–90 天）、温室面积（100–20,000 m²）、随机种子 seed（0–99,999）。
- 简化热模型参数：采暖热泵等效 `COP = 2.6`，制冷等效 `COP = 3.1`。所有电量均为**电表侧等效电量 kWh**（不含燃气等直接燃料热耗）。
- 默认注入 6 类合成异常片段（45 天默认配置下共 **35 小时**真值标签）：
  `非计划补光 lighting_left_on`（5h）、`通风异常开启 vent_stuck_open`（6h）、`表计读数恒值 meter_flatline`（6h）、`温控回路异常过冲 hvac_overrun`（7h）、`夜间基础负荷偏高 night_base_load`（7h）、`短时异常功率冲击 power_surge`（4h）。

### 3.2 导出合成样本与 CLI

平台内置数据模型在线运行，无需落盘；若要把合成数据保存成 CSV 做外部测试或分享：

```bash
# 生成冬季 45 天合成 CSV 与 .meta.json（默认写入 data/generated/，已被 .gitignore 忽略）
python scripts/generate_data.py --preset winter --days 45 --seed 42

# 纯净无异常数据 / 不带事后标签列
python scripts/generate_data.py --days 14 --no-anomalies --out data/generated/clean_14d.csv
python scripts/generate_data.py --days 14 --no-labels --out data/generated/unlabeled_14d.csv

# 重新生成数据字典文档（源数据以 config.py 中 DATA_DICTIONARY 为准）
python scripts/generate_data.py --dictionary-only --dictionary-out docs/data_dictionary.md
```

每次生成同时输出元数据 JSON，记录预设、面积、种子、注入类型计数、`COP` 假设、CSV 的 **SHA-256** 以及“合成演示数据非实测”的声明。CLI 也可以通过 `pip install -e .` 后以 `gel-generate-data` 命令调用。

### 3.3 导入外部 CSV（严格校验，绝不静默回退）

在左侧边栏“数据来源”选择 **导入外部 CSV**。支持 UTF-8（含 BOM）自动识别，失败回退 GB18030；文件上限 50MB，行数上限 200,000 行。

- **必需 8 列**：`timestamp, outdoor_temp_c, indoor_temp_c, target_temp_c, solar_radiation_wm2, ventilation_rate_pct, lighting_kw, energy_total_kwh`（通风开度是 `0–100` 百分比，不是 `0–1` 小数：数值越出 `[0,100]` 直接拒绝；若全部数值落在 `[0,1]` 区间，给出“确认是否 0–1 比例、需先乘以 100”的非阻断提示，平台不擅自换算）。
- **分项列整组可选**：6 个 `energy_*_kwh` 分项列必须全部提供或全部省略；若超过 10% 的行分项之和与总电量偏差超过 `max(0.5 kWh, 3%)`，判定口径不一致并拒绝导入。
- **默认拒绝项**：负总电量、负补光功率、通风越出 `[0,100]`、太阳辐射 `< -10 W/m²`（`-10` 到 `0` 之间的轻微负噪声归零并披露）。
- **清洗动作全部披露在页面报告与警告中**：
  - 时间戳混合格式解析、排序、重复时间戳保留最后一条并计数；无法解析的时间戳行剔除。
  - 数值强转失败按缺失处理；线性插值严格最多连续 **3 个**缺失点（超过 3 个的连续缺失段不做插值），仍缺关键值的整行剔除并披露（不强行编造）。导入报告的 `dropped_rows_total` 包含坏时间戳行、重复时间戳行与长缺口剔除行的全部减少量。
  - 可选列（风速、湿度、CO₂、灌溉量、计划补光标志）缺失或残余缺失时填默认值/中位数并逐条列出警告。
  - 中位时间间隔不是 60 分钟时只警告（提示滚动窗口按行数近似），**不静默重采样**。
- **标签与来源隔离**：上传文件中的 `synthetic_anomaly_flag` / `synthetic_anomaly_type` 一律剥离；即便文件声明 `is_synthetic=True`，也强制改写为 `is_synthetic=False` 并给出提示。
- **不静默回退**：未上传、解析失败、校验不通过或清洗后不足 24 行时，页面显示错误并提供 48 行格式样例下载，**绝不偷偷切回内置合成数据**。48 行样例来自合成器但剥离了标签、标记 `is_synthetic=False`，可直接上传测试外部导入链路。
- **数据量门槛**：≥24 行可做异常检测与预警；≥96 行（4 天）才拟合归因模型。24–95 行时归因页和情景页明确提示数据量不足，其余视图正常工作。

完整字段说明见 [`docs/data_dictionary.md`](docs/data_dictionary.md)。

---

### 寒区温室热工、气象与国外参数边界对照（不改合成负荷与 F1 基准）

本仓新增温室能耗对照组条目（`used_in_model` 全部为 `false`）用于热工边界与方法对照，**完全不修改本仓合成演示负荷模型与异常检测基准**（冬季融合 F1 **0.941** 保持不动；README 既有的“合成物理负荷/演示上限”诚实声明全部保留）。

1. **推荐性传热系数 K 值标准补正（纠正“无 K 值表”笼统说法，同时明确非强制限额）**：我国并无针对国内温室单位面积年度采暖能耗的现行强制性限额国标，但已有 **GB/T 29148-2012《温室节能技术通则》**（现行，2013-10-01 实施）与 **NY/T 5001-2025《连栋温室节能设计规范》**（农业农村部公告第 976 号，2025-12-09 发布、**2026-05-01 实施**）给出**推荐性**传热系数 K 值——严寒/寒冷地区周年连栋温室屋面 K 宜 `<6.7`、严寒地区墙面 K 宜 `<1.8`、寒冷地区墙面 K 宜 `<3.7` W/(m²·℃)（4.3.1 条推荐值）；资料性附录 A/B 逐项数值尚未逐页核原文，暂不引用。北京地标 DB11/T 820-2011 保温被 K≤1.70 W/(m²·K)、热节省率≥77.3% 仅作参考线，非东北强制阈值。
2. **沈阳与东北城市气象参数（GB 50176-2016 附录 A 与 GB 50736-2012 口径并列，不可混用）**：
   - 沈阳（1C 区，GB 50176-2016）：**HDD18 = 3929 ℃·d、CDD26 = 25 ℃·d、供暖室外计算温度 tw = −18.1℃、供暖期 Z = 150 d、采暖期室外平均温度见标准附录、累年最低日均温度 −26.8℃**。
   - 沈阳 GB 50736-2012 口径在 DB21 地方标准中的摘录值为 **−16.9℃**（与 GB 50176 附录 A 的 −18.1℃ 并列标注来源差异，GB 50736 附录 A 原表未直接逐项核，对应待核验条目 `gh_pend_4_2`）。
   - GB 50736-2012 气象统计期为 **1971–2000 年**（非部分材料误写的 1981–2010 年），跨年气候归一化必须统一统计期。
   - 长春（HDD18=4642、CDD26=12、tw=−20.8℃、Z=165d、采暖期均温 −6.7℃）与哈尔滨（HDD18=5032、CDD26=14、tw=−22.4℃、Z=167d、均温 −8.5℃，1B 区）仅作严寒区跨站对照。
   - 已废止温室标准（如 GB/T 18622-2002、DB21/T 1975-2012）只入防误引黑名单条目，严禁引用其参数；商业导购网页与工具可编辑默认值未入仓。
3. **国外能耗与传热参数严格隔离，禁止直接套用沈阳**：荷兰 WUR Rapport 2025-150（总耗 94.8 PJ、同比 +2.6%）与 Rapport 2026-099（DOI `10.18174/726097`）、加拿大阿尔伯塔旧指南燃料 2–4 GJ/m²（蔬菜约 2、花卉约 4）/太阳辐射 4–6 GJ/m²、ASABE EP406.4 U 值（单玻+内幕 4.0、双层膜+内幕 2.5 W/(m²·℃)）均受当地气候、作物结构、燃料价格和连栋内幕保温条件约束，**只能作国际量级对照**。
4. **度时指标与负荷口径边界**：HDD18（建筑供暖度日）不替代作物基温对应的积温指标；GB 55015-2021 为全文强制节能规范但未单列种植温室专项限额；DB23/1270-2019 的 `qS=q/η1` 拆分公式只借系统/末端计量口径，不作温室限额。
5. **ERA5 与中国气象数据网（CMA）边界**：ERA5 single levels / ERA5-Land 官方产品与 CC BY 4.0 许可已核（ERA5-Land 固化档延迟约 2–3 个月、ERA5-Land-T 近实时档约 5 天；`total_evaporation` 改名对月平均目录的影响范围待核）；中国气象数据网官方五级用户体系（匿名/一般/实名/单位/科研）、三级数据分类与 API 限单位用户可用已核，但配额细则与商业再分发协议未核，整体登记为待核验（`gh_pend_7_7`，`used_in_model: false`）。

### 境外温室实测数据非能耗管线沙箱、禁止校准边界与寒区实测数据排查结论

> **天花板不降级**：本仓合成物理负荷声明与既有异常检测基准（冬季融合 F1 **0.941**）原样保留。以下两个境外公开数据集仅用于**管线机制沙箱验收**，在 manifest 条目、代码常量、测试断言三处硬标记 **`energy_measured=false`**、**`climate_zone != Shenyang`**（非沈阳寒区日光温室），角色均为 `pipeline_sandbox`，`used_in_model=false`（verify 强制拦截任何把 `energy_measured` 翻为 true 或 `climate_zone` 改成 `Shenyang` 的漂移）。数据本体**不随仓镜像分发**，均由开发者自拉取并核对锁定 SHA-256。

#### D-03（AGC 第 3 届 / Koidra.AGC2022.1）：温湿-CO₂ 状态转移与异常管线沙箱

- **自拉取与校验和**：
  ```bash
  python scripts/fetch_greenhouse_sandbox_data.py --dataset d03 --out-dir data/external/pipeline_sandbox
  python scripts/fetch_greenhouse_sandbox_data.py --dataset d03 --out-dir data/external/pipeline_sandbox --verify-only
  ```
  三个文件的锁定 SHA-256：`Reference/GreenhouseClimate.csv` = `a58349fab639dae58064aaa0e143636399b5165471d15e866d4ce867f56b3abf`、`Reference/GreenhouseControls.csv` = `2ad2261352ceafd1998692b41e158cfd59a4f94ae2b60531f375a2dd99aafa47`、`weather.csv` = `cb60a6ec04a090e63759d5ed05292beee90e65470acc9f55e5e50932c7933358`。拉取失败或哈希不符时脚本响亮报错退出，绝不生成合成数据顶替。
- **实测口径纠正（以解压实测为准）**：气候表 `GreenhouseClimate.csv` 实测为 **12,384 行**、`2022-02-01 00:00` 至 `2022-03-15 23:55` 共 **43 天跨度**，每天 288 个采样点（**5 min 名义网格**，单点时间戳有分钟级抖动，间隔 p10=240 s / 中位 300 s / p90=360 s）——纠正原审核包未解压估算的「15 min / 35 天」。开度列为双列 **`VentLee`（0–100）与 `VentWind`（0–83.5）**（原文件无单列 `Vent`）；室外气象表 `weather.csv` 的 `'Tout '`、`'Pyrgeo '` 列名带尾随空格，沙箱加载代码已显式 `.strip()` 清洗并测试锁定。
- **严格用途与代理量标注（代码注释 / manifest / README 三处一致）**：只做温湿-CO₂ 状态转移与异常管线测试。供暖输入采用 `u_heat=(Tpipe−Tair)×5 W/(m²·K)`，**它是代理量，不得读作实测能耗/成本/碳排**；数据内**没有实测供暖功率、没有 CO₂ 质量流量**，室外 CO₂ 浓度 **`420 ppm` 是假设值**而非实测值。由于未供暖时段 `Tpipe` 常为 0（最小 0、最大 71.3 °C），原式代理量会出现负值（负值来源已用 `heating_positive_flag` 标志位分离说明，仅用于管线符号逻辑测试，绝不作热量解释）。
- **许可原文核查记录（核查日期 2026-12-30）**：审核时点未取到许可原文；本次接入实际在线核到：
  - CEAOD/Data 加工仓该子目录 `LICENSE` 原文为 **MIT License（`Copyright 2023 Koidra Tech Inc.`）**，原文件链接 `https://github.com/CEAOD/Data/blob/main/GH_Lettuce/Koidra.AGC2022.1/LICENSE`（raw URL HTTP 200 核到 MIT 正文）；
  - 4TU 原始包 `https://data.4tu.nl/datasets/21960932`（DOI `10.4121/21960932.v1`）原页 JSON-LD 明确写 `"license": "https://creativecommons.org/licenses/by/4.0/"`（**CC BY 4.0**）。
  - 注：同系列其他图像集的许可不可类推；本条只依据上述已核原文链接。数据仍坚持自拉取、不随仓分发。

#### D-05（南非东向温室拱棚 Mendeley `54htxm94bv.1`）：空间梯度异常与执行器迟滞告警沙箱

- **自拉取与校验和**：
  ```bash
  python scripts/fetch_greenhouse_sandbox_data.py --dataset d05 --out-dir data/external/pipeline_sandbox
  python scripts/fetch_greenhouse_sandbox_data.py --dataset d05 --out-dir data/external/pipeline_sandbox --verify-only
  ```
  v1 `Full Data Set.csv` 文件 id `64b5ed0a-9cd2-4d4e-82a7-4de0a42cf4df`，官方 API v1 元数据 SHA-256 与本地自拉取文件实算均为 **`e4051527575af636c0e9be940ec6f8b084ed31743d1441371d69647455c4191a`**（1,877,161 字节）。沙箱只处理 v1 主数据文件（官方 v1 `Training Set.csv` 的 SHA-256 `81624b3b...` 与 v2 不同，为避免跨版本混用不纳入锁定清单）。
- **实测口径与原始缺陷如实披露**：v1 `Full Data Set.csv` 实测 **45,832 行 9 列**；`Time` 列中位间隔 **301 秒**（约 5 min），跨午夜回绕 164 次（约 **165 天**跨度，原审核草稿估算 162 天以实测回绕口径为准）；**原始 `Date` 列格式异常（首行 `1931/12/22`、末行 `2014/06/23`）**，故沙箱**不依赖其公历年份**，按行序与 `Time` 时分秒推进构造单调相对分钟数（测试含跨午夜回绕断言）。三点温湿为 `Temperature Front/Middle/Back` 与 `Humidity Front/Middle/Back`（温度含 0 °C 异常读数，已单列传感器异常标志），执行器列 `Fan/Wet Wall State` 取 `'T'`/`'F'`。
- **严格用途与 MeteoBlue 插值边界**：只许做**空间梯度异常**（`Temperature Front − Temperature Back` 绝对差实测中位 1.0 °C、P99 6.0 °C、最大 24 °C，阈值 8 °C 检出测试）与**执行器迟滞告警**（29 m 拱棚以中部传感器控风机湿帘：**高于 30 °C 开、降至 22 °C 关，8 °C 迟滞带**；实测迟滞越限检出 `fan_on & T<22` 共 **3** 点、`~fan_on & T>30` 共 **1** 点，测试锁定精确计数）测试。配套 `Training Set.csv` / `Test Set.csv` 中的室外太阳辐射与室外气温来自 **MeteoBlue 插值**（外部网格插值/气象来源），**非同址拱棚实测**；沙箱主测试只使用 `Full Data Set.csv` 的三点温湿与执行器布尔状态。该数据集**无供暖实测、无 CO₂ 实测、无光照实测**。
- **许可原文核查记录（核查日期 2026-12-30）**：Mendeley 数据页 `https://data.mendeley.com/datasets/54htxm94bv/1` 的 JSON-LD 明示 `"license": {"url": "http://creativecommons.org/licenses/by/4.0", "text": "CC BY 4.0"}`——即**数据集许可为 CC BY 4.0**；伴随论文的 `CC BY-NC-ND` **不是数据许可**，禁止拿论文许可替代数据集许可（反之亦然）。自拉取不镜像原则继续执行。

#### 禁止校准边界（三条硬禁令）

1. **禁止用境外数据校准沈阳冬季采暖负荷基线/峰谷分布/能耗归因系数**：D-03、D-05 气候背景、围护结构与种植场景均非沈阳寒区日光温室，严禁将其状态分布、代理热流或风机运行比例用于校准本仓合成负荷基线或归因模型。
2. **禁止把代理量或计算量读作实测真值**：`u_heat` 代理量、AGC 系列 `computed` 能耗字段、D-05 `Training/Test` 中的 MeteoBlue 插值室外辐射/气温与假设的 `420 ppm` 室外 CO₂ 均非本场景实测能耗真值。
3. **禁止混淆许可主体**：禁止把伴随论文许可写成数据集许可、把加工仓工具代码许可随意套用于原包，或将未核到许可原文的同系列图像集许可类推使用；论文许可 ≠ 数据集许可，工具仓许可 ≠ 源数据许可。

#### 寒区实测数据排查结论

- **结论定版**：截至核查日，在公开渠道**未找到「沈阳/东北寒区日光温室冬季实测供暖能耗」的开放数据集**。本仓合成负荷声明不降级，F1 **0.941** 基准不受影响。
- **已排查来源精简清单**：① 中文期刊学位论文公开检索（多数仅有能耗汇总统计图/表，无逐时原始供暖功率表开放下载）；② 加拿大政府开放数据门户（命中建筑轮廓、温室气体 GHG 排放核算等关键词碰撞结果，非温室供暖能耗实测）；③ UCI Machine Learning Repository（检索温室供暖能耗无命中）；④ ScienceDB 表面线索复核（见下方更正）及 Mendeley/Zenodo 相关检索（南非/热带/温带温室温湿多，寒区冬季供暖能耗实测开放集未命中）。
- **原包链接张冠李戴更正（仅在此处说明一次）**：前期温室包列为待人工核验的两条 ScienceDB 寒区日光温室线索 `D-10` 与 `D-11` 经打开原页核实**链接实物不符**——`D-10`（dataSetId 前缀 `6411e5aa`）链接实物为寒区**建筑室外热舒适与室内过热**数据集《From cold stress to dual thermal risks...》，`D-11`（dataSetId 前缀 `63369446`）链接实物为 **CERN 生态站植物物候**数据集《CERN plant phenological observation data sets》，二者均与日光温室供暖无关，已**直接弃用删除**，不再以「待核验线索」保留或派人工核验。
- **补齐真值的远期路径（仅登记一句，本次不执行）**：后续可通过定向联系相关论文作者索取冬季供暖原始逐时 CSV，或在沈阳/东北试点寒区日光温室加装热量表与电表开展实测采集；在此之前绝不伪造或冒充寒区实测供暖能耗。

> 其他温室候选数据集（AGC 第 1/2/4 届、D-06/D-07/D-08/D-09 与弃用的 D-12 等）的未采用原因已登记于 [`docs/已评估未采用数据集清单.md`](docs/已评估未采用数据集清单.md)，仅作防重复调研备查、不接入模型或沙箱。

## 4. 方法边界（结果解读与使用口径）

1. **“归因”分成两件事，界面分开讲**：
   - **分项计量构成核算**是会计恒等式（6 个分项电耗之和 = 总电量），可直接回答“电花在哪些设备类型上”。
   - **驱动因素模型归因**是 Ridge 线性模型的**统计相关分解**，回答“在保持其他模型输入不变的相关结构下，气象/设定/排程特征与电耗的线性关联有多大”。**非严格因果效应**：未观测的作息、设备老化、围护结构污损等会进入“未解释残差”或混杂相关系数。
2. **评估与可视化分离**：报告的 `Test R² / Test MAE` 严格来自**时间顺序后 20% 留出集**（训练只用前段，绝不用未来预测过去），并在训练段内做 5 折 `TimeSeriesSplit`；置换重要性只在**未参与训练的测试集**上计算（`hour_sin` 与 `hour_cos` 用同一排列同组置换以保持相位）。而瀑布桥接和情景推演使用**全量重拟合模型**以利用全部观测信息，两者在界面和文档中明确区分。
3. **瀑布为什么闭合且残差不是 0**：线性模型关于参考点（各特征中位数）可精确相加；从“基准参考点预测”加各组净效应得到“模型预测均值”，再加上单列的**“未解释残差均值”**才等于“实际观测均值”。残差被诚实地摆上台面，而不是摊派进某个驱动因素里造假。
4. **异常检测三路互补，而不是堆一个黑盒**：
   - 规则法对“非计划补光、高通风且不利室外温差、过设定切换缓冲期后室温偏差大”精确率极高但覆盖窄（默认融合中规则法 Precision = 1.000，Recall = 0.457）。
   - 期望能耗基线用 `HistGradientBoostingRegressor(loss="absolute_error")` 拟合，**只用外生天气/设定/时钟排程特征，故意不放通风开度**——否则通风异常会抬高自己的期望基线，把自己的热损失掩盖掉。残差尺度用全局 MAD（带下限）防止局部方差塌缩放大正常噪声。
   - 孤立森林只看绝对电量会把午后温和功率冲击漏在正常夜间冷晨负荷分布里；加入 `residual_kwh`（实际 − 期望）作为上下文特征后，对功率冲击的识别显著改善。
   - 设定切换缓冲期（默认 2 小时）源于真实调试发现：每天 06:00 目标温度从 16°C 阶跃到 20°C，温室热惯性导致室温暂未跟上，若不加缓冲，硬规则“温差 >2°C”会在每天正常升温阶段反复误报。
5. **预警风险指数不是概率**：`risk_index ∈ [0,100]` 是由峰值强度、超额电量、持续跨度和最大室温偏差线性加权的**排序分**，阈值 70/50/30 仅映射为 `严重/高/中/低` 优先级，用于帮助人工安排巡检先后顺序。
6. **情景推演是模型条件响应，不是现场控制仿真**：它保持其他模型输入不变、改变某个外生输入，看 Ridge 预测值变化多少；不模拟温室热惯性闭环反馈。系统同时报告情景后各特征**越出训练取值范围（OOD）的行占比**，提醒对超出历史样本区间的推演保持谨慎。

更深入公式与参数见 [`docs/methodology.md`](docs/methodology.md)。

---

### 数据真实性与国际对标边界补充（2026-12-29 核验）

- **真实气象 ≠ 真实负荷**：默认合成演示数据的温室负荷 **100% 为合成物理模型生成**；沈阳公开气象案例的**气象温度 100% 来自真实公开 ERA5/ERA5-Land 再分析**（本地缓存 `13,176` 小时，CC BY 4.0），但驱动出的温室能耗负荷仍是物理负荷模型估算，**不是该地点真实温室的电表实测账单**。引用节能率或节能归因结果时必须同时声明这两个口径。
- **荷兰/北欧设施园艺基准不可直接套沈阳**：荷兰 WUR《Energemonitor van de Nederlandse glastuinbouw 2025》（报告号 `2026-099`）等欧洲监测数据反映的是高纬度海洋性/温带气候、特定玻璃温室结构、密集补光与天然气/地热混合供热体系的年均指标；沈阳属严寒气候区，冬季采暖度日、太阳辐照日变化、保温被覆盖作息、作物品种与能源价格结构完全不同。**国际能耗强度（kWh/m² 或 MJ/m²）和碳排放基准只能作背景量级参考，禁止直接作为沈阳温室的节能率基线或达标阈值**。
- **DML（双重机器学习）因果去偏的核心假设**：`greenhouse_lens/analytics/causal_drift.py` 的 `dml_partial_linear_plr` 基于部分线性模型 `Y = θ·T + g(X) + ε`：① 处理效应线性可分且因果方向明确；② **条件可忽略混杂**（控制变量 `X` 已包含所有共同原因，不存在未观测混杂因子）；③ **处理重叠性/正性**（控制 `X` 后处理变量仍有非平凡残差变异，代码已做精确线性共线预检，但强近似共线会使标准误急剧放大）；④ **时间序列阻塞交叉拟合有效隔离**：采用连续块折并设 `embargo`（默认 24h）隔离相邻时段自相关泄漏，标准误使用 Newey–West HAC（默认带宽 24h）处理残差自相关。满足上述假设时正交得分 `mean(t_res·(y_res−θ·t_res))≈0` 消除一阶干扰函数正则化偏差，但 **DML 不会自动证明因果**，结论仍依赖领域机理假设与固定随机种子下的可复现计算。

<!-- BEGIN:DATA_SOURCE_TABLE -->
<!-- 本表由 scripts/verify_data_sources.py 根据 docs/data_sources.json 自动生成，请勿手改。 -->
> **数据口径与演示占比说明**：主基准负荷 100% 为合成演示负荷（非田间实测温室电耗）；另有沈阳专题案例使用 100% 真实公开 ERA5 再分析气象（13,176 小时缓存）驱动演示物理负荷模型——气象真实与负荷演示分开标注，绝不混称实测。
> **核验状态说明**：`已复核` 表示于 2026-12-29 在线打开官方来源页核对过原文文号、数值或许可条款；`演示参数` 表示模型人为设定的演示假设（非外部实测事实）；`待核验` 表示外部线索尚未核到官方原页原文，强制不进入基准模型。

| 名称 | 指标 / 口径与数值 | 版本 / 时点 | 许可与使用限制 | 核验状态 | 进基准模型 | 来源链接 | 下载方式 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 沈阳采暖季真实 ERA5 再分析气象缓存（2022–2024） | Open-Meteo Historical Archive API（ERA5/ERA5-Land）逐时温度缓存，占该专题气象输入 100%；负荷仍为演示物理模型｜13176 | 2022-10-15 至 2024-04-15（本地抓取缓存于 2026-12-27） | 气象数据 CC BY 4.0，须署名 Weather data by Open-Meteo.com；Open-Meteo 免费 API 服务限非商业用途 | 已复核 | 是 | [原页](https://open-meteo.com/en/docs/historical-weather-api) | 运行 python scripts/export_open_meteo_case.py --check 复算（或 --help 查看重新拉取参数） |
| 默认主基准合成温室能耗与异常扰动数据 | 默认基准负荷/能耗曲线为代码实时机理合成（合成演示占比 100%，非温室实测电耗）；例外说明：气象归一化与沈阳实证模块使用已入库真实 ERA5 气象缓存（见 gh_shenyang_era5_cache）驱动模型合成负荷｜100 | v0.1.0 默认演示配置 | MIT License（合成演示数据，禁止当实测温室能耗引用） | 演示参数 | 是 | [原页](https://github.com/LHC-0305/greenhouse-energy-lens/blob/main/README.md) | 运行 python scripts/generate_data.py 自定义天数生成 |
| Open-Meteo 数据许可与免费 API 服务条款边界 | API 返回数据按 CC BY 4.0 授权；免费 API 服务仅允许非商业用途（日调用 <10,000 次）｜CC BY 4.0 | 2026-12-29 在线复核现行条款页 | 数据 CC BY 4.0；免费 API 服务非商业限制（商业调用须订阅付费 API 套餐） | 已复核 | 否 | [原页](https://open-meteo.com/en/terms) | 网页阅读条款原文 |
| 全国碳市场 CEA 收盘价（外部市场参考） | 上海环交所全国碳排放权交易综合价格时点收盘（仅外部参考，不进温室模型默认碳成本）｜91.29 | 2026-12-28 15:00 时点（开盘90.00、最高91.70、最低89.99） | 交易所公开行情（引用须标明时点，禁止当固定价或实时价） | 已复核 | 否 | [原页](https://www.cneeex.com/zhhq/quotshown.html) | 人工访问官方行情页查看最新值 |
| 荷兰温室园艺能源监测年报（国际对标参考） | 《Energemonitor van de Nederlandse glastuinbouw 2025》（报告号 2026-099）｜2026-099 | 2025 统计年度（2026 年 11 月出版） | 机构公开研究报告（引用须署名；图表再分发遵原报告版权条款） | 已复核 | 否 | [原页](https://edepot.wur.nl/726097) | 从 edepot.wur.nl/726097 官方页面下载 PDF 核对页码 |
| ERA5-Land CDS 直接下载与 Climate.OneBuilding TMYx 许可细则 | 外部补充气候数据源（CDS 动态页面许可正文未提取到，TMYx 依各提供机构条款） | 持续更新数据集（具体版本下载时确定） | CDS 许可条款需在下载页面人工确认；TMYx 站点含 NOAA ISD 等多机构来源条款 | 待核验 | 否 | [原页](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land) | 需注册 CDS 账号并确认条款后下载；本仓不分发 |
| 能耗分解加法桥手算对账例（冬季后 20% 留出时段） | 参考均值 29.087 + 气象驱动净效应 9.762 = 模型预测 38.849；再加未解释残差 0.008 = 实际均值 38.857 kWh｜38.857 | v0.1.0 | MIT License（模型手算对账例） | 演示参数 | 否 | [原页](https://github.com/LHC-0305/greenhouse-energy-lens/blob/main/README.md) | 核对 README 手算核对段落与单元测试闭合断言 |
| 负结果/安慰剂压力测试记录：无节能暖冬下朴素法虚报与归一化修正 | 注入真实节能率 η=0.0% 的暖冬压力测试：朴素日均能耗对比虚报节能 22.65%，气象归一化节能率回落至 -0.32%｜-0.32 | v0.1.0 当前冻结基准 | MIT License（压力测试实跑结果） | 演示参数 | 否 | [原页](https://github.com/LHC-0305/greenhouse-energy-lens/blob/main/README.md) | 运行 python3 scripts/export_weather_normalization.py --check 复核 |
| 温室结构荷载与结构设计国标边界（GB/T 51183-2016 / GB/T 51424-2022） | 1.1：GB/T 51183-2016 农业温室结构荷载规范，设计基准期 30 年、雪荷载基准期 50 年推算 10/15/20 年；1.2：GB/T 51424-2022 农业温室结构设计标准，无能耗限值｜GB/T 51183-2016（2017-04-01实施）结构设计基准期30年、雪荷载基准期50年；GB/T 51424-2022（2022-05-01实施）规定轻钢塑料大棚/日光/连栋主体+玻璃围护结构类型划分；均属结构荷载与几何分类边界，不含采暖能耗限值 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 国家/行业标准公开元数据与条款引用（标准正文版权受保护，注明标准号来源，不标开放内容许可） | 已复核 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/std_list) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 已废止温室标准防误引黑名单（仅记录标准号与废止状态，严禁引用旧参数） | 1.3：GB/T 18622-2002 / 18621-2002 已废止；1.14：DB21/T 1975-2012 辽沈Ⅰ型已废止｜GB/T 18622-2002 已于2017-12-15废止（2017年第31号公告）、GB/T 18621-2002 废止状态多源一致（具体废止日期未逐项核原文）、DB21/T 1975-2012《辽沈Ⅰ型日光温室》已作废（替代标准未检出，2019年曾立项修订合并） | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 国家/行业标准公开元数据与条款引用（标准正文版权受保护，注明标准号来源，不标开放内容许可） | 已复核 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/std_list) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 温室建设服务与民用建筑节能规范适用边界（GB/T 43182-2023 / GB 55015-2021） | 1.4：GB/T 43182-2023 温室建设服务规范，无公开数值；1.5：GB 55015-2021 全文强制、未见温室专项｜GB/T 43182-2023（2023-09-07发布实施）为日光/连栋/大棚建设服务规范，无公开热工数值；GB 55015-2021（住建部公告2021年第173号，2022-04-01实施，全文强制）总则1.0.2适用新建/扩建/改建民用建筑及工业建筑，未单列种植温室专项限值 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 国家/行业标准公开元数据与条款引用（标准正文版权受保护，注明标准号来源，不标开放内容许可） | 已复核 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/std_list) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| GB 50736-2012 供暖室外计算温度方法与气象统计期边界（1971–2000） | 1.6：GB 50736-2012 附录 A 294 台站、不保证 5 天、临界 5℃；4.6：不保证 5 天/临界 5℃/逐时度时法｜GB 50736-2012 第4.1.2/4.1.17条方法已核：供暖室外计算温度按“历年平均不保证5天”与临界温度5℃口径；官方统计期为1971–2000年（部分资料误写为1981–2010年须纠正）；部分原强制性条文已被GB 55015-2021替代衔接；逐时HDH为项目自定义积温方法而非该标准原文 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 国家/行业标准公开元数据与条款引用（标准正文版权受保护，注明标准号来源，不标开放内容许可） | 已复核 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/std_list) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| GB 50176-2016 热工设计规范与 HDD18/CDD26 度时数方法边界（含沈阳） | 1.7：GB 50176-2016 HDD18/CDD26、热阻算法；4.3：沈阳 HDD18/CDD26｜GB 50176-2016（2017-04-01实施）：HDD18为历年供暖度日数均值口径；沈阳属严寒C区（1C区），HDD18=3929、CDD26=25（附录A已核）；注：HDD18为建筑供暖度日指标，不直接替代作物温度基温/积温需求HDH | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 国家/行业标准公开元数据与条款引用（标准正文版权受保护，注明标准号来源，不标开放内容许可） | 已复核 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/std_list) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 农业行业标准：日光温室与连栋温室建设/设计标准边界组 | 1.9：NY/T 3024-2016 日光温室建设标准；1.10：NY/T 3223-2018 日光温室设计规范；1.11：NY/T 2970-2016 全称待核验｜NY/T 3024-2016《日光温室建设标准》（2016-11-01发布、2017-04-01实施，代替NYJ/T 07-2005，现行，热工限值条款未逐项开正文）；NY/T 3223-2018《日光温室设计规范》（2018-06-01实施，含采暖/卷被/电气章节，采暖负荷公式与K表具体数值未核正文）；NY/T 2970-2016《连栋温室建设标准》（现行，2017-04-01实施，含节能节水章） | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 国家/行业标准公开元数据与条款引用（标准正文版权受保护，注明标准号来源，不标开放内容许可） | 已复核 | 否 | [原页](https://hbba.sacinfo.org.cn/stdList) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| JB/T 10594-2006 温室透光覆盖材料/机械行业标准方法边界 | 1.12：JB/T 10594 年份待核验｜JB/T 10594-2006（2006-10-11实施），多份现行标准体系目录列为现行；涉及透光、密封与结构性能边界，具体数值表未逐页核正文 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 国家/行业标准公开元数据与条款引用（标准正文版权受保护，注明标准号来源，不标开放内容许可） | 已复核 | 否 | [原页](https://hbba.sacinfo.org.cn/stdList) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 辽宁地方标准 DB21/T 4481.1-2026 日光温室宜机化规划与设计边界 | 1.15：DB21/T 4481.1-2026 宜机化规划与设计｜地方标准备案系统存在性已核；发布日期备案记录2026-08-30与标准封面2026-08-31不一致（如实并列注记），2026-09-30实施；同系列DB21/T 4481.3发布日期未核 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 国家/行业标准公开元数据与条款引用（标准正文版权受保护，注明标准号来源，不标开放内容许可） | 已复核 | 否 | [原页](https://dbba.sacinfo.org.cn/stdDetail/8621aca133316b4803e823e26812aac9) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 保温被传热系数 K≤1.70 与热节省率≥77.3% 北京地标参考线（DB11/T 820-2011） | 1.16：DB11/T 820-2011 保温被 K≤1.70 等；3.1：保温被 K≤1.70（R≥0.588）；3.2：热节省率≥77.3% / 保温率≥65%｜DB11/T 820-2011 原件表1核实（2011-12-01实施）：保温被传热系数K≤1.70 W/(m²·K)（对应热阻R≥0.588 (m²·K)/W）、热节省率≥77.3%（定义为加保温覆盖后传热系数相对降低率）；北京地方标准仅作夜间散热参考线而非东北强制阈值，现行状态未逐项复核；另“保温率≥65%”不在该标表1项且来源未核，本仓不采用 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 公开政策报告/期刊文献数值引用并署名来源（未标开放内容许可） | 已复核 | 否 | [原页](https://i7.antpedia.com/standard/pdf/1/2211/DB11_T%20820-2011.pdf) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 供热系统能耗指标计量口径参考（DB23/1270-2019 系统/末端拆分） | 2.4：黑龙江居住建筑 qS 供热系统能耗指标定义｜黑龙江 DB23/1270-2019：qS=q/η1（系统侧指标）、qb=q/(η1·η2)（含锅炉侧），η1=0.92、燃煤锅炉η2=0.75；仅借鉴系统/末端能耗拆分计量口径，严禁作为温室单位面积采暖能耗限额 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 公开政策报告/期刊文献数值引用并署名来源（未标开放内容许可） | 已复核 | 否 | [原页](https://zfcxjst.hlj.gov.cn/zfcxjst/c114948/202001/31215436/files/%E9%BB%91%E9%BE%99%E6%B1%9F%E7%9C%81%E5%B1%85%E4%BD%8F%E5%BB%BA%E7%AD%91%E8%8A%82%E8%83%BD%E8%AE%BE%E8%AE%A1%E6%A0%87%E5%87%86.pdf) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 全国设施农业宏观规模背景（国家统计局 2025 设施农业面积） | 2.5：2025 全国设施农业 3996 万亩、设施蔬菜≥2 亿吨｜国家统计局官方发布核实：2025年全国设施农业面积约3996万亩（折合≈266.4万公顷）；原包“设施蔬菜产量≥2亿吨”子项未核到统计原表，不列入已核数值，仅作宏观规模背景不拆解单棚能耗 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 公开政策报告/期刊文献数值引用并署名来源（未标开放内容许可） | 已复核 | 否 | [原页](https://www.stats.gov.cn/sj/zxfb/) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 保温材料与围护墙导热系数/传热阻实验室文献对照组 | 3.3：发泡聚乙烯 λ=0.033 W/(m·℃)；3.5：静态热箱测试法（新疆农业科学 2025）；3.6：实心砖墙 λ=0.81｜发泡聚乙烯导热系数λ=0.033 W/(m·℃)（《农业工程学报》2015,31(20):186-193，实验室干燥态芯材测试层级，同文附再生棉/喷胶棉约0.11–0.13供对比）；《新疆农业科学》2025（期刊官网PDF已核）静态热箱测试法及样本传热阻0.8–2.7 (m²·℃)/W（新疆地区样本区间，含实验室-现场误差来源）；实心砖墙λ=0.81 W/(m·℃)（DB14/T 571-2010表9等多源一致，工程应用必须叠加外保温层综合计算） | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 公开政策报告/期刊文献数值引用并署名来源（未标开放内容许可） | 已复核 | 否 | [原页](http://www.xjnykx.com/cn/article/pdf/preview/10.6048/j.issn.1001-4330.2025.02.020.pdf) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 抚顺采暖与通风室外计算温度对照（辽中量级参照，不替代沈阳） | 4.1：抚顺采暖计算 -20℃、采暖期均温 -6.3℃、通风计算 -13.5℃｜抚顺市住建局供热专项规划（2021–2035）原文核实三值：采暖室外计算温度-20℃、采暖期室外平均气温-6.3℃、通风室外计算温度-13.5℃；注DB21统计表另有-5.5℃采暖期均温口径差异；仅作辽宁中部城市量级参照 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 公开政策报告/期刊文献数值引用并署名来源（未标开放内容许可） | 已复核 | 否 | [原页](https://zjj.fushun.gov.cn/zjw/) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 东北严寒区长春与哈尔滨 GB 50176-2016 供暖气候参数边界对照 | 4.4：长春设计温度/HDD/供暖期/风速；4.5：哈尔滨设计温度/HDD/供暖期/风速｜GB 50176-2016附录A已核：长春 HDD18=4642、CDD26=12、供暖室外计算温度tw=-20.8℃、供暖期Z=165d、采暖期室外平均温度-6.7℃；哈尔滨 HDD18=5032、CDD26=14、tw=-22.4℃、Z=167d、采暖期平均温度-8.5℃（严寒B区/1B区）；风速参数未核，跨站仅作极寒边界对照 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 国家/行业标准公开元数据与条款引用（标准正文版权受保护，注明标准号来源，不标开放内容许可） | 已复核 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/std_list) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 气象统计期年代际偏移使用提示（1971–2000 统计基准） | 4.7：气候年代际偏移提示｜气候态年代际偏移方向可作背景参考；原包误写统计期为1981–2010，官方GB 50736-2012统计期为1971–2000，引用跨年归一化前必须先统一统计期；“尚未切换最暖30年”细节未核，不作确定结论 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 公开政策报告/期刊文献数值引用并署名来源（未标开放内容许可） | 已复核 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/std_list) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 荷兰玻璃温室能耗国际对照（Rapport 2025-150 与 2026-099，严格隔离） | 5.1：荷兰 2024 温度校正 0.99 GJ/m²、总耗近 95 PJ；5.2：荷兰 2025 初值：9948ha、可再生 15.3 PJ/16.0%、校正单平 -0.1%、WKK 10.4BkWh、CO₂ 5.3Mton｜WUR Rapport 2025-150 荷兰温室总能源消耗94.8 PJ（同比+2.6%）可由荷兰政府能源监测报告核；0.99 GJ/m²温度校正单耗仅行业媒体转述未WUR原表直核；WUR Rapport 2026-099（DOI 10.18174/726097，2026-11发布，官方库链接 https://edepot.wur.nl/726097 ）存在，9948 ha面积与WKK 10.4 BkWh细节未逐项直核、反推0.96 GJ/m²属粗略毛估；荷兰能源结构/作物/气候差异大，严禁外推套用沈阳 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 公开政策报告/期刊文献数值引用并署名来源（未标开放内容许可） | 已复核 | 否 | [原页](https://www.rijksoverheid.nl/documenten/2025/11/19/energiemonitor-glastuinbouw-2024-1) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 加拿大阿尔伯塔温室能耗旧版指南区间对照（修正取值与年份口径） | 5.3：阿尔伯塔燃料约 2 GJ/m²、太阳辐射 5–6 GJ/m²｜旧版指南PDF原文区间核实为：燃料能耗2–4 GJ/m²（蔬菜约2、花卉约4 GJ/m²）、太阳辐射4–6 GJ/m²（原包误取下限写2并标成2025新报告年份，实为旧指南上传日期）；仅作高寒地区国际量级对照，禁套沈阳基准 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 公开政策报告/期刊文献数值引用并署名来源（未标开放内容许可） | 已复核 | 否 | [原页](https://agga.ca/wp-content/uploads/2025/11/Energy-savings-technologies-for-Alberta-greenhouses.pdf) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| ASABE EP406.4 温室围护传热系数 U 值与地面供暖参考（国外连栋口径） | 5.4：ASABE 单玻+内幕 U=4.0 W/(m²·℃)；5.5：ASABE 双层 PE+内幕 U=2.5；5.6：ASABE 地面供暖 47–78 W/m²｜ANSI/ASAE EP406.4 JAN2003(R2008) Table 1 原文数值核实：单玻+内幕U=4.0、双层PE薄膜+内幕U=2.5 W/(m²·℃)（现行替代版标准未核）；地面供暖47 W/m²（0.30m管距多孔混凝土条件）原文已核，78 W/m²上限未逐项核；属国外连栋内保温幕条件，非东北日光温室前墙外保温被口径 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 公开政策报告/期刊文献数值引用并署名来源（未标开放内容许可） | 已复核 | 否 | [原页](https://asabe.org/Standards) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| ERA5 再分析气象产品（single levels / monthly / timeseries）CDS 官方元数据对照 | 7.1：ERA5 single levels 0.25° 逐时、1940–、延迟约 5 天、CC-BY 4.0、total_evaporation 改名；7.2：ERA5 single-levels timeseries 单点；7.3：ERA5 monthly averaged｜ERA5 single levels：0.25°×0.25°、1940年至今、更新延迟约5天、Copernicus CC BY 4.0许可，DOI 10.24381/cds.adbb2d47；变量名total_evaporation改名提示：CDS产品页标2026-12-14与ECMWF论坛帖2026-12-15日期表述差异（论坛帖称其他目录不受影响，月平均产品改名范围标待核，见 https://forum.ecmwf.int/t/cc-by-licence-to-replace-licence-to-use-copernicus-products-on | ERA5 系列 CDS 现行产品版本（1940年至今数据集） | Copernicus 开放数据许可（CC BY 4.0，再使用时按官方要求署名） | 已复核 | 否 | [原页](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels?tab=overview) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| ERA5-Land 陆面再分析与 ERA5 Complete 备用产品元数据边界 | 7.4：ERA5 Complete N320/137 层；7.5：ERA5-Land hourly 0.1°/9km、4 层土壤 0–289cm、延迟约 3 月；7.6：ERA5-Land timeseries 单点｜ERA5-Land hourly：0.1°（约9km）、4层土壤温湿（0–289cm），DOI 10.24381/cds.e2161bac已核；延迟官方口径修正为：固化月度档滞后约2–3个月、ERA5-Land-T近实时档滞后约5天（原包expver内部标志说法未核不写）；ERA5-Land timeseries产品页（https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-timeseries?tab=overview ）存在但DOI尾段未全核；ERA5 Complete N320 | ERA5 系列 CDS 现行产品版本（1940年至今数据集） | Copernicus 开放数据许可（CC BY 4.0，再使用时按官方要求署名） | 已复核 | 否 | [原页](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land?tab=overview) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 推荐性温室节能传热系数 K 值标准边界补正（GB/T 29148-2012 与 NY/T 5001-2025） | 补正“无K值标准表”旧说法：我国已有GB/T 29148-2012《温室节能技术通则》（现行，2013-10-01实施）与NY/T 5001-2025《连栋温室节能设计规范》（农业农村部公告第976号，2025-12-09发布、2026-05-01实施）推荐K值——严寒/寒冷地区周年连栋温室屋面K宜<6.7、严寒地区墙面K宜<1.8、寒冷地区墙面K宜<3.7 W/(m²·℃)（4.3.1条推荐值非强制限额）；资料性附录A/B逐项K表数值未逐页核原文，暂不引用｜补正“无K值标准表”旧说法：我国已有GB/T 29148-2012《温室节能技术通则》（现行，2013-10-01实施）与NY/T 5001-2025《连栋温室节能设计规范》（农业农村部公告第976号，2025-12-09发布、2026-05-01实施）推荐K值——严寒/寒冷地区周年连栋温室屋面K宜<6.7、严寒地区墙面K宜<1.8、寒冷地区墙面K宜<3.7 W/(m²·℃)（4.3.1条推荐值非强制限额）；资料性附录A/B逐项K表数值未逐页核原文，暂不引用 | 标准与公告现行版本以审核核实时点为准（详见各分项实施日期） | 国家/行业标准公开元数据与条款引用（标准正文版权受保护，注明标准号来源，不标开放内容许可） | 已复核 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/std_list) | 国家标准全文公开系统/行业标准备案平台/官方机构或期刊官网公开页面查询元数据与公开条款 |
| 温室能耗待核验留痕 #1.13：JB/T 10297-2001 等加热/术语/电气 | JB/T 10297-2001 等加热/术语/电气｜JB/T 10297-2001 等加热/术语/电气 | 待核原文具体版本年份与发布时点 | 仅登记公开来源线索与待核事项，未获原文逐项核实时不标数据开放许可 | 待核验 | 否 | [原页](https://hbba.sacinfo.org.cn/stdList) | 官方标准平台/期刊官网/气象数据门户检索原页（部分正文受限或未提取） |
| 温室能耗待核验留痕 #2.1：东北日光温室年度单位面积采暖能耗基准 | 东北日光温室年度单位面积采暖能耗基准｜东北日光温室年度单位面积采暖能耗基准 | 待核原文具体版本年份与发布时点 | 仅登记公开来源线索与待核事项，未获原文逐项核实时不标数据开放许可 | 待核验 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/std_list) | 官方标准平台/期刊官网/气象数据门户检索原页（部分正文受限或未提取） |
| 温室能耗待核验留痕 #2.2：东北连栋温室年度单位面积采暖能耗基准 | 东北连栋温室年度单位面积采暖能耗基准｜东北连栋温室年度单位面积采暖能耗基准 | 待核原文具体版本年份与发布时点 | 仅登记公开来源线索与待核事项，未获原文逐项核实时不标数据开放许可 | 待核验 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/std_list) | 官方标准平台/期刊官网/气象数据门户检索原页（部分正文受限或未提取） |
| 温室能耗待核验留痕 #2.3：玻璃温室最大热负荷分布（农业现代化研究 2007 转引农业工程学报 2006） | 玻璃温室最大热负荷分布（农业现代化研究 2007 转引农业工程学报 2006）｜玻璃温室最大热负荷分布（农业现代化研究 2007 转引农业工程学报 2006） | 待核原文具体版本年份与发布时点 | 仅登记公开来源线索与待核事项，未获原文逐项核实时不标数据开放许可 | 待核验 | 否 | [原页](https://nyxdhyj.isa.ac.cn/cn/article/pdf/preview/20070230.pdf) | 官方标准平台/期刊官网/气象数据门户检索原页（部分正文受限或未提取） |
| 温室能耗待核验留痕 #3.4：保温被 K 与风速 v 回归 | 保温被 K 与风速 v 回归｜保温被 K 与风速 v 回归 | 待核原文具体版本年份与发布时点 | 仅登记公开来源线索与待核事项，未获原文逐项核实时不标数据开放许可 | 待核验 | 否 | [原页](https://www.ingentaconnect.com/content/tcsae/tcsae/2015/00000031/00000020/art00026) | 官方标准平台/期刊官网/气象数据门户检索原页（部分正文受限或未提取） |
| 温室能耗待核验留痕 #3.7：复合北墙总 K | 复合北墙总 K｜复合北墙总 K | 待核原文具体版本年份与发布时点 | 仅登记公开来源线索与待核事项，未获原文逐项核实时不标数据开放许可 | 待核验 | 否 | [原页](http://www.tcsae.org/cn/article/pdf/preview/10.11975/j.issn.1002-6819.2016.03.025.pdf) | 官方标准平台/期刊官网/气象数据门户检索原页（部分正文受限或未提取） |
| 温室能耗待核验留痕 #3.8：冻/融土 λ=1.67/0.79（JGJ 118-2011） | 冻/融土 λ=1.67/0.79（JGJ 118-2011）｜冻/融土 λ=1.67/0.79（JGJ 118-2011） | 待核原文具体版本年份与发布时点 | 仅登记公开来源线索与待核事项，未获原文逐项核实时不标数据开放许可 | 待核验 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/std_list) | 官方标准平台/期刊官网/气象数据门户检索原页（部分正文受限或未提取） |
| 温室能耗待核验留痕 #4.2：沈阳供暖室外计算温度/采暖期/极端低温/风速 | 沈阳供暖室外计算温度/采暖期/极端低温/风速｜沈阳供暖室外计算温度/采暖期/极端低温/风速 | 待核原文具体版本年份与发布时点 | 仅登记公开来源线索与待核事项，未获原文逐项核实时不标数据开放许可 | 待核验 | 否 | [原页](https://openstd.samr.gov.cn/bzgk/std/std_list) | 官方标准平台/期刊官网/气象数据门户检索原页（部分正文受限或未提取） |
| 温室能耗待核验留痕 #7.7：中国气象数据网许可/配额待核验 | 中国气象数据网许可/配额待核验｜中国气象数据网许可/配额待核验 | 待核原文具体版本年份与发布时点 | 仅登记公开来源线索与待核事项，未获原文逐项核实时不标数据开放许可 | 待核验 | 否 | [原页](https://data.cma.cn/data/index.html) | 官方标准平台/期刊官网/气象数据门户检索原页（部分正文受限或未提取） |
| D-03 AGC 第 3 届 Koidra.AGC2022.1 非能耗管线沙箱（境外生菜温室气候控制） | 仅温湿-CO2 状态转移与异常管线测试：Tair/Rhair/CO2air/Tpipe/VentLee/VentWind + 室外 Iglob/Tout；u_heat=(Tpipe−Tair)×5 W/(m²·K) 为代理量，室外 CO2 420 ppm 为假设值｜实测 12,384 行，2022-02-01 至 2022-03-15 共 43 天跨度（5 min 名义网格带时间戳抖动，非原审核未解压估计的 15 min/35 天）；三文件 SHA-256 锁定 | 核查与自拉取日期 2026-12-30（AGC 2022 赛季加工版） | 加工仓子目录 LICENSE 原文为 MIT（Copyright 2023 Koidra Tech Inc.：https://github.com/CEAOD/Data/blob/main/GH_Lettuce/Koidra.AGC2022.1/LICENSE）；4TU 原包原页 JSON-LD 声明 CC BY 4.0（https://data.4tu.nl/datasets/21960932） | 已复核 | 否 | [原页](https://github.com/CEAOD/Data/tree/main/GH_Lettuce/Koidra.AGC2022.1) | python scripts/fetch_greenhouse_sandbox_data.py --dataset d03 --out-dir data/external/pipeline_sandbox（自拉取 + 三文件 SHA-256 校验，本体不入 git） |
| D-05 南非东向温室拱棚温湿与风机迟滞非能耗管线沙箱（Mendeley 54htxm94bv.1） | 仅空间梯度异常与执行器迟滞告警测试：29 m 拱棚三点 DHT22 温湿 + Fan/Wet Wall State（'T'/'F'）；30°C 开 / 22°C 关 8°C 迟滞；无供暖、无 CO2、无光照实测｜v1 Full Data Set.csv 45,832 行（Time 中位间隔 301 s 约 5 min，跨午夜回绕 164 次约 165 天跨度），官方 SHA-256 锁定 | Version 1（10.17632/54htxm94bv.1；许可核查与拉取日期 2026-12-30） | 数据集页 JSON-LD 明示 CC BY 4.0（原文链接 http://creativecommons.org/licenses/by/4.0）；注意伴随论文许可 CC BY-NC-ND 不是数据许可，本仓按数据集页 CC BY 4.0 原文并坚持自拉取不镜像 | 已复核 | 否 | [原页](https://data.mendeley.com/datasets/54htxm94bv/1) | python scripts/fetch_greenhouse_sandbox_data.py --dataset d05 --out-dir data/external/pipeline_sandbox（自拉取 v1 文件并核对官方 SHA-256 e4051527575af636...） |
<!-- END:DATA_SOURCE_TABLE -->

## 5. 可复现基准（合成数据实测输出）

以下结果来自本仓库代码在开发机（Windows，Python 3.11.9，scikit-learn 1.9.1，pandas 3.1.2）上的实际运行，默认参数 `days=45, area_m2=1000, seed=42, strategy=vote`。

**一键复现命令**：

```bash
python scripts/evaluate_demo.py --md-out docs/benchmarks.md
```

完整结果同时保存在 [`docs/benchmarks.md`](docs/benchmarks.md)：
### 结果图速览（实跑导出的中文静态结果图）

以下 4 张图由 `python scripts/export_readme_figures.py` 从本节同一基准运行直接生成，未手工修图；外部无分项电表数据或无真值数据在网页报告导出时会自动降级为对应的诚实图型。

![图 1 典型周能耗结构、室温跟踪与分项构成](docs/images/01_energy_overview.png)

![图 2 冬季留出时段驱动归因桥接与置换重要性](docs/images/02_attribution_decomposition.png)

![图 3 各异常检测器 Precision/Recall/F1 与融合召回结构](docs/images/03_anomaly_performance.png)

![图 4 室外降温 5°C 反事实推演曲线与各预设响应](docs/images/04_counterfactual_scenario.png)

### 异常检测（小时级，相对合成注入标签的事后评分）

| 季节 | 方法 | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| winter | 规则阈值 | 16 | 0 | 19 | 1.000 | 0.457 | 0.627 |
| winter | 稳健残差 MAD | 35 | 3 | 0 | 0.921 | 1.000 | 0.959 |
| winter | 孤立森林 | 32 | 12 | 3 | 0.727 | 0.914 | 0.810 |
| winter | **投票融合（≥2 票，默认）** | **32** | **1** | **3** | **0.970** | **0.914** | **0.941** |
| transition | **投票融合（≥2 票）** | 31 | 9 | 4 | 0.775 | 0.886 | 0.827 |
| summer | **投票融合（≥2 票）** | 26 | 1 | 9 | 0.963 | 0.743 | 0.839 |

> **如何客观解读这组数字（不夸大）**：
> - 过渡季 `稳健残差 MAD` 单独使用 FP=50（Precision 0.412），说明非线性季节转换期单变量残差误报多；投票融合借助其他两路交叉确认，把 FP 压到 9，F1 提升到 0.827——这体现了**融合互补的真实价值**，而非把每个子模型都调到满分。
> - 三个季节的**规则法 FP 全为 0**（缓冲期机制生效）。
> - 夏季投票融合召回 0.743 偏低，主要因为小幅夜间基础负荷抬升（额外 9.5–13.5 kWh/1000m²）在夏季强降温背景下相对不明显。公开仓库保留这一真实局限，不靠删样本或硬调阈值把分数刷到 1.0。

### 驱动因素归因与情景方向自检

| 季节 | Train R² | Test R²（时间后 20% 留出） | Test MAE (kWh) | CV MAE (kWh) |
| --- | ---: | ---: | ---: | ---: |
| winter | 0.933 | 0.939 | 1.717 | 2.424 |
| transition | 0.808 | 0.771 | 3.285 | 3.318 |
| summer | 0.953 | 0.897 | 1.465 | 1.491 |

室外温度整体下调 5°C（其余模型输入不变）的模型预测电量平均变化：winter **+6.008 kWh/h**（增耗供暖）、transition **+5.341 kWh/h**、summer **−4.841 kWh/h**（减耗降温）——方向符合热平衡直觉。同时 winter 有 17.5% 的行因采暖度时等特征越出训练范围而被标记 OOD，界面同步展示该比例。

### 加性分解示例（冬季，后 20% 留出时段 216 h 均值）

冬季后 20% 留出时段加法桥接对账：参考 29.087 + 驱动净效应 +9.762 = 模型预测 38.849；加未解释残差 +0.008 = 实际均值 38.857 kWh（后 20% 留出时段 216 小时均值）

手算核对（3 位小数展示值）：29.087 + 9.762 = 38.849，38.849 + 0.008 = 38.857，三项相加完全闭合。桥接显式展示“未解释残差”行，绝不靠归一化把残差隐去。区间内部未舍入浮点值闭合误差 < 1e-9（由单元测试断言）。

### 能量守恒与 KPI 手算对账（默认排放因子 0.55 kgCO₂/kWh）

冬季 45 天合成数据总电量 41,722.51 kWh，分项最大逐时闭合误差 2.84e-14 kWh（浮点精度量级），单位面积强度 41.723 kWh/m²

| 预设 | 小时数 | 总电量 (kWh) | 分项最大逐时闭合误差 (kWh) | 单位面积强度 (kWh/m²) | 估算碳排放 (tCO₂) |
|---|---:|---:|---:|---:|---:|
| winter（冬季） | 1,080 | 41,722.51 | 2.84e-14 | 41.723 | 22.95 |
| transition（过渡季） | 1,080 | 20,142.16 | 1.42e-14 | 20.142 | 11.08 |
| summer（夏季） | 1,080 | 25,575.43 | 1.42e-14 | 25.575 | 14.07 |

手算核验（冬季行）：`41,722.51 ÷ 1,000 m² = 41.72251 kWh/m² ≈ 41.723`；`41,722.51 × 0.55 ÷ 1000 = 22.9474 tCO₂ ≈ 22.95`。分项占比四舍五入显示合计为 100%，未舍入原始占比之和严格等于 1。

### 复现与一致性核验命令

```bash
python scripts/evaluate_demo.py --days 45 --seed 42 --output data/generated/metrics.json
python scripts/export_readme_figures.py            # 实跑生成 4 张 PNG、JSON、benchmarks.md 并自检 README
python scripts/export_readme_figures.py --check    # 秒级离线核验 README 数字与基准一致（CI 必跑）
python examples/quickstart_energy_attribution.py   # 能耗守恒与 Ridge 归因桥接示例（导出仅写临时目录）
python examples/anomaly_detection_and_alerts.py    # 异常检测、预警流转与 HTML 报告示例（导出仅写临时目录）
```

---

## 6. 测试与代码质量

```bash
pip install -r requirements-dev.txt
ruff check .
ruff format --check .
python3 scripts/verify_data_sources.py --check
pytest -q
```

<!-- BEGIN:TEST_COUNT -->
> **测试计数声明（口径分开）**：`pytest --collect-only` 实测收集测试项数 **126** 项；源码 AST 统计 `test_*` 函数定义数 **110** 个（差值 16 项来自 `parametrize` 展开；含非能耗管线沙箱新增测试 11 个函数）。全量通过/跳过数以实跑 `pytest -q` 汇总行为准（本地已自拉取缓存数据时真实回放测试不跳过）。
<!-- END:TEST_COUNT -->

- `tests/test_generator_and_schema.py`：生成器可复现性、分项会计恒等式、外部 CSV 全部校验/清洗/披露规则、48 行样例回传。
- `tests/test_anomaly_and_alerts.py`：纯净合成数据上规则法 0 误报、融合策略票数单调性、**篡改/删除真值标签后预测结果逐位不变**（验证真值绝不进入预测）、预警事件分组与处置记录纯函数不可变性。
- `tests/test_attribution_and_kpis.py`：特征白名单防内源变量泄漏、时间切分无未来泄漏、瀑布桥接残差闭合至 `1e-9`、情景方向与 OOD 标记、KPI 守恒。
- `tests/test_cli_and_dependencies.py`：CLI 输出与 SHA-256 元数据、`requirements.txt` 与 `pyproject.toml` 依赖严格同步、包入口与部署配置存在性。
- `tests/test_external_sandbox.py`：D-03/D-05 非能耗管线沙箱测试（温湿-CO₂ 状态转移、`u_heat` 代理量与 420 ppm 假设值边界、空间梯度与 30/22 °C 迟滞告警、硬标记 `energy_measured=false` 与 `climate_zone != Shenyang`、SHA-256 校验失败响亮报错；本地已自拉取缓存时对真实文件做全量回放，未拉取时显式跳过回放并保留全部逻辑测试）。
- `tests/test_privacy_boundary.py`：全仓库源码/文档扫描（不含专有算法缩写、内部参数常数、外部受限项目代号、个人绝对用户路径字面量）、按测试规则仓库非豁免目录（跳过 `data/generated|raw|private|external`）内无 `.csv`/`.xlsx` 等表格数据文件（公开 ERA5 气象缓存以 `.json` 数据文件及 `.meta.json` 元数据形式存放于 `data/public/`），且无 `.env`/`secrets.toml`/`*.pem`/`*.key` 密钥文件、`.gitignore` 拦截私有数据与密钥。
- `tests/test_app_smoke.py`：基于 Streamlit `AppTest` 的无头端到端测试——6 个视图切换、次级交互控件、预警表单保存/重置/换种子隔离、外部 CSV 带毒标签上传剥离、无分项列 CSV 全页面兜底、非法 CSV 不静默回退、48 行小样本降级渲染。
- `tests/test_export_and_handcheck.py`：KPI 手算核对、分项守恒 `<1e-9`、P/R/F1 由整数混淆计数复算、处置记录纯函数不可变、CSV/Excel 公式注入防护与回读、表名清洗去重与冻结首行、HTML XSS 转义/自包含/两次字节一致/无 figure 泄漏、静态图在 `rcdefaults()` 下零缺字告警、公开函数 docstring 检查、`examples/` 子进程实跑不留文件、导出中心 AppTest（含 48 行无归因外部降级）。
- `tests/test_readme_consistency.py`：README 包含基准 JSON 全部 `check_strings` 与 4 张 PNG，`docs/benchmarks.md` 与 JSON 逐字一致，子进程 `--check` 退出码 0，无个人绝对路径。

> **工程细节（高负载机器 AppTest 超时排查经验）**：Streamlit `AppTest` 默认超时很短（3 秒）。在 CPU 被其他任务占满（如本机实测 CPU 100%）的环境中，脚本子线程冷启动 `import sklearn.ensemble` 单次可能耗时近 30 秒，导致**应用本身正常但测试误判超时**。`tests/conftest.py` 在启动 AppTest 计时前先预导入重型库（子线程共享主进程 `sys.modules`），并在模型拟合中用 `threadpoolctl.threadpool_limits(limits=2)` 限制 OpenMP 线程过度争抢；`app.py` 模型调用本身在热缓存下单次约 1 秒级。

GitHub Actions 工作流（`.github/workflows/ci.yml`）在 Python 3.11 / 3.12 矩阵上执行 Ruff 检查、格式检查、全量测试、CLI 冒烟测试，并在独立 job 中启动真实 `streamlit run` 服务验证 `/_stcore/health` 与首页 HTML 可访问。 CI 与 Dockerfile 均安装 Noto CJK 字体，确保 Linux 环境下静态图中文标签不缺字；容器构建未在本机实测（本机未安装 Docker），已做非 root 运行、字体与静态配置核验。

---

## 7. 部署到 Streamlit Community Cloud（已开源）

本仓库代码本身不主动发起任何网络请求，也不依赖任何 Secrets，因此可直接部署到 Streamlit Community Cloud 做公开演示：

1. 先完成 [`docs/open_source_checklist.md`](docs/open_source_checklist.md) 的所有**阻塞项**，将净室仓库推送至你自己的 GitHub 账号。
2. 登录 <https://share.streamlit.io>（使用 GitHub 授权）。
3. 点击 **Create app → Deploy a public app from GitHub**（或按平台当期界面选择从 GitHub 仓库部署），填写：
   - Repository：`<你的GitHub用户名>/greenhouse-energy-lens`
   - Branch：`main`
   - Main file path：`app.py`
   - Advanced settings 中 Python version 选择 **3.11**。
4. 部署完成后平台会自动读取根目录 `requirements.txt` 安装依赖并启动 `app.py`。

注意事项：
- 免费社区云实例在长时间无访问后会休眠，首次唤醒需要等待数十秒；实例内存有限，请勿在公开演示地址鼓励他人上传超大 CSV（代码已限制 ≤200,000 行 / ≤50MB）。
- 用户上传的 CSV 仅在服务端会话内存中处理，平台代码不将其写入磁盘或发送到第三方；但公开部署时仍应在说明中提醒访客“不要上传涉密或受限数据”。
- 若后续接入任何外部 API 或数据库，才需要使用 Streamlit Secrets；届时请保持 `.streamlit/secrets.toml` 在 `.gitignore` 中被忽略。

---

## 8. 项目结构

```text
greenhouse-energy-lens/
├── app.py                          # Streamlit 入口：导航、侧边栏参数、缓存、数据源分支、会话隔离
├── run_app.py                      # 使用当前解释器启动 streamlit run app.py 的薄封装
├── start.bat / start.sh            # Windows / Unix 一键启动入口
├── scripts/
│   ├── start_windows.ps1           # Windows 自动建 .venv、哈希增量装依赖并启动
│   ├── start_unix.sh               # macOS/Linux 等价脚本
│   ├── generate_data.py            # 合成数据 CSV + SHA-256 元数据 CLI、数据字典导出
│   ├── evaluate_demo.py            # 命令行复现 README/基准文档中的指标表
│   └── export_readme_figures.py    # 一键生成 4 张 README PNG、JSON、benchmarks.md 并支持 --check 离线核验
├── examples/
│   ├── quickstart_energy_attribution.py      # 能耗守恒与归因桥接手算对账（临时目录导出）
│   └── anomaly_detection_and_alerts.py       # 异常检测、预警流转与 HTML 报告导出（临时目录导出）
├── greenhouse_lens/
│   ├── config.py                   # 常量、特征白名单、预设、融合策略、数据字典、版本号
│   ├── benchmark.py                # 基准计算与 README 字符串/图表唯一真源（可复算导出）
│   ├── plots.py                    # Matplotlib 中文静态图（4 张 README/报告图，自动选中文字体）
│   ├── reporting.py                # CSV/Excel 防公式注入、多表工作簿、自包含离线 HTML 报告渲染
│   ├── export_service.py           # 纯函数导出编排：KPI/事件/模型结果 → Excel/CSV/HTML 字节流
│   ├── data/
│   │   ├── generator.py            # 简化热平衡合成器与 6 类异常注入（无外部依赖数据）
│   │   ├── features.py             # 派生特征与白名单防泄漏断言
│   │   └── schema.py               # 外部 CSV 严格校验、清洗与逐条披露报告
│   ├── analytics/
│   │   ├── kpis.py                 # 确定性 KPI、分项构成、日/小时汇总
│   │   ├── attribution.py          # Ridge 归因、组别置换、瀑布桥接、情景推演
│   │   └── anomaly.py              # 规则/稳健残差/孤立森林/投票融合与事后评分
│   ├── alerts/
│   │   └── service.py              # 事件聚合、风险指数、启发式分类、会话内处置流转纯函数
│   ├── viz/
│   │   └── charts.py               # Plotly 交互图表（统一带来源水印与边界说明）
│   └── ui/
│       ├── context.py              # AppContext、展示时段过滤与全量位置映射
│       ├── common.py               # 全局样式、来源横幅、讲解要点、CSV 导出
│       └── views/                  # 5 个独立页面视图模块
├── tests/                          # 单元测试、净室扫描测试、AppTest 集成测试
├── docs/                           # 方法、数据字典、架构、基准、开源前检查清单
├── .github/workflows/ci.yml        # GitHub Actions CI
├── .streamlit/config.toml          # 主题与 Streamlit 服务端配置（关闭统计上报）
├── Dockerfile / .dockerignore      # 非 root 容器构建与持久忽略规则
├── pyproject.toml                  # 包元数据、入口点、Ruff 与 pytest 配置
├── requirements.txt                # 运行依赖（与 pyproject 同步，有一致性测试）
├── requirements-dev.txt            # 开发与测试依赖
├── LICENSE                         # MIT（版权行可在发布前替换为你的名字或组织名）
└── ROADMAP.md / CONTRIBUTING.md / SECURITY.md / CHANGELOG.md
```

---

## 9. 平台技术摘要与实现口径

- **模拟器与数据边界**：基于简化热平衡方程与一阶热惯性构建确定性合成数据模拟器，内置 6 类异常片段与事后真值标签，严格区分合成演示数据与外部导入数据。
- **能耗归因**：Ridge 驱动因素分解（时间顺序留出评估 + 5 折时序交叉验证 + 组别置换重要性 + 含未解释残差闭合瀑布图），在保持物理解释性的同时量化温度、太阳辐射与设备排程贡献。
- **异常检测融合**：三路通用检测器（规则阈值、外生 HGB 期望基线 + 全局 MAD 稳健残差/恒值检测、上下文孤立森林 + 投票融合），在默认冬季合成预设上投票融合相对注入真值取得 Precision 0.970 / Recall 0.914（事后合成标签指标，非现场实测性能）。
- **工程与安全边界**：严格 CSV 校验与清洗披露（不静默兜底）、预警事件聚合与会话级处置流转、多工作表 Excel 与离线自包含 HTML 报告导出；内置分项能量守恒与碳排、混淆矩阵 P/R/F1 复算、加性桥接残差闭合三组手算对账测试，以及 GitHub Actions CI、无头 AppTest 与防真值/私有数据泄漏测试。

---

---
## 10. 路线图、贡献与许可证

- 后续版本计划（**未实现功能均明确标注“规划中”**）：[`ROADMAP.md`](ROADMAP.md)
- 开发规范与贡献流程：[`CONTRIBUTING.md`](CONTRIBUTING.md)
- 安全边界与漏洞报告：[`SECURITY.md`](SECURITY.md)
- 变更记录：[`CHANGELOG.md`](CHANGELOG.md)
- **正式推送到 GitHub 前必读**：[`docs/open_source_checklist.md`](docs/open_source_checklist.md)（包含代码知识产权与开源许可确认、Git 历史检查、许可证署名替换等阻塞项）。

本仓库采用 **MIT License**（见 [`LICENSE`](LICENSE)）。当前版权行写作 `Greenhouse Energy Lens contributors`，正式公开发布前可按你的偏好改为个人姓名或组织名（见开源前检查清单）。感谢 NumPy、pandas、scikit-learn、Streamlit、Plotly、Matplotlib、openpyxl、threadpoolctl 与 Ruff 开源社区提供基础组件。

---

<!-- CAUSAL_DML_SECTION_START -->
## 11. 因果双重机器学习（DML）去偏与持续效率漂移诊断（实测结果）

> **数据与因果边界（先读这段再看数字）**
> - **因果基准是半合成验证数据，不是田间实测因果效应**：真实温室运行数据里“处理变量（通风开度）”与天气高度内生混杂、且没有可观测的随机分配实验对照，直接拿观测数据跑因果回归会混入未观测混杂。因此本模块显式构造结构方程：真实偏效应 `θ_true = 0.42 kWh/百分点通风开度上调`，内生行为机制 `T = clip(15 + 0.05·solar + 1.2·(T_out−13) + u_t, 0, 80)`，非线性基线 `g(X)` 含 1.3 次采暖幂次、二次冷负荷拐点与辐照×低温交叉项，扰动 `u_t`、`ε_y` 均为 AR(1) 自相关过程。
> - **为什么用 Monte Carlo 而非单次点估计对比**：单次估计误差 = 结构偏差 + 抽样噪声，单次估计偏差小可能只是运气好。基准固定气象 `X`（`weather_seed=42`，`N=2160 h`），变换 **16 个独立噪声种子** 重复拟合，报告 MC 平均偏差、跨种子经验 SD、RMSE 与 95% CI 经验覆盖率（`R=16` 下覆盖率量化步长为 `1/R = 6.25 个百分点`）。
> - **漂移监测用纯净合成物理仿真 + 显式人工注入偏移**（`inject_anomalies=False` 生成基线数据，第 42 天 `t=1008 h` 起注入占预期电耗 4% / 6% / 8% 的持续偏移，24h 爬升后维持平台），不声称代表真实田间故障率。
> - **可忽略性（无未观测混杂）与重叠性（positivity）是因果识别前提**：若还有未观测因素影响操作员开风机与电耗，DML 也无法消除这部分偏差。

### 11.1 因果去偏：朴素 OLS vs 线性控制 OLS vs 阻塞交叉拟合 DML

**模型与公式**
- 部分线性模型（PLR）：`Y = θ·T + g(X) + ε`，`T = m(X) + v`。DML（Chernozhukov et al., 2018）先在各折训练样本上拟合干扰函数 `ĝ(X) ≈ E[Y|X]` 与 `m̂(X) ≈ E[T|X]`，再用折外残差做 Frisch–Waugh–Lovell 正交化回归：

  `θ̂_DML = Σ_i (T_i − m̂_-k(i)(X_i))·(Y_i − ĝ_-k(i)(X_i)) / Σ_i (T_i − m̂_-k(i)(X_i))²`

- **阻塞时间序列 K 折 + embargo 隔离带**：默认 `K = 5` 个连续时间块折，训练集剔除测试折前后各 `embargo = 24 h` 的样本，防止 AR(1) 自相关序列跨训练/验证边界“偷看未来残差”。
- **小时级 Newey–West HAC 标准误**：`SE(θ̂) = sqrt(LRV(ψ)) / (sqrt(N)·J)`，其中正交矩得分 `ψ_t = t_res,t·(y_res,t − θ̂·t_res,t)`（样本均值精确为 0，`J = mean(t_res²)`），长期方差 `LRV(ψ) = γ0 + 2 Σ_{l=1}^L (1 − l/(L+1)) γ_l`。默认带宽 **`L = 24 h`**（覆盖一个完整昼夜自相关周期）：通用样本量经验式 `floor(4·(N/100)^{2/9})` 在 `N≈2160` 时仅给 `L≈7`，对 `φ≈0.8` 的 AR(1) 序列（`0.8^6≈0.26`）截断过早会低估标准误。`L = 0` 时严格退化为 White HC0（有手算单测对拍）。

**实测去偏结果**（默认 `max_iter=120` 的 `HistGradientBoostingRegressor` 干扰模型，`threadpool_limits(1)` 保证跨运行确定性）：

| 估计方法 | MC 平均 θ | MC 偏差 | 跨种子经验 SD | MC RMSE | 95% CI 经验覆盖率 |
|---|---:|---:|---:|---:|---:|
| 朴素一元OLS(Y~T，无控制) | -0.4141 | -0.8341 | 0.0269 | 0.8345 | 0.0% |
| 线性控制OLS(Y~T+线性X) | 0.4553 | +0.0353 | 0.0572 | 0.0657 | 100.0% |
| 阻塞交叉拟合DML(HGB+HAC) | 0.4255 | +0.0055 | 0.0401 | 0.0392 | 100.0% |

- **符号反转的混杂故事**：朴素一元 OLS 的 MC 平均估计为 **`-0.4141`**，不仅偏离真值 `0.42`，而且**符号反了**（把“天气暖→少采暖→能耗低”的共因效应错当成“多开通风→省电”的因果效应），其 95% CI 覆盖真值比例为 `0.0%`。
- **非线性遗漏与样本外泛化**：线性控制 OLS（`Y ~ T + 线性X`）把 MC 平均拉回 `+0.4553`，但非线性 `g(X)` 未被线性项完全吸收，仍残留系统性正偏差 **`+0.0353`**（`MC_RMSE = 0.0657`）。
- **DML 实测提升（非编造、来自 `docs/causal_dml_deepening_results.json`）**：DML 的 MC 平均 `θ` 为 **`0.4255`**，MC 偏差仅 **`+0.0055`**，较线性 OLS 绝对偏差降低 **`84.34%`**、较朴素 OLS 降低 **`99.34%`**；RMSE 较线性 OLS 下降 **`40.39%`**、较朴素 OLS 下降 **`95.30%`**。重叠度核验：气象混淆对处理变量的折外解释度 `R²(T|X)` 平均为 `0.8454`，处理后残差标准差 `t_res_std` 平均 `7.30` 个百分点（残差变异非零但有限——这也是 DML 仍保留 `≈0.04` 量级经验 SD 的原因）。
- **诚实局限**：`R=16` 下线性 OLS 与 DML 的 95% CI 经验覆盖率均为 `100%`，略偏保守（L=24 的 Bartlett HAC 标准误均值 `0.0498` 大于跨种子经验 SD `0.0401`）。

![DML Monte Carlo 偏差与安慰剂](docs/images/05_dml_monte_carlo_bias_and_placebo.png)

### 11.2 因果安慰剂检验（循环移位周长）

对处理变量 `T` 分别做 `168 / 336 / 504` 小时的循环移位（均为 7 天周长的整数倍，保留边际分布、自相关谱与昼夜/周相位，仅打断真实因果同步）：

| 循环移位 shift (h) | 重复次数 | 安慰剂平均 θ | 平均绝对 θ | 95% CI 覆盖 0 比例 |
|---:|---:|---:|---:|---:|
| 168 | 16 | +0.0078 | 0.0612 | 81.25% |
| 336 | 16 | +0.0073 | 0.0471 | 93.75% |
| 504 | 16 | -0.0200 | 0.0399 | 100.00% |

- 合计 `48` 个安慰剂估计的** pooled 平均 θ = `-0.0016`**（紧贴 0），标准差 `0.0634`；95% CI 覆盖 0 的比例为 **`91.67%`**（略低于名义 95%，主要出现在 `shift=168h` 组：`81.25%`——说明周长整数倍循环移位仍可能通过气象慢周期残留微弱间接相关，不能把它当成严格的随机化实验）。

### 11.3 在线滚动保形 vs 固定参考 Page CUSUM：持续效率退化监测

**为什么分开看“防误报”和“持续漂移”**：异常检测里“运行环境缓慢变化时保持名义虚警率”和“设备效率持续退化时持续报警”是两个**互相冲突**的目标——任何会把阈值自适应贴合新基线的方法，在设备缓慢劣化时都会把劣化后的能耗当成新的正常水平。本实验把四类方法放在完全相同的基线与时间上对比：

- **基线与校准切分**（严格互不重叠）：第 0–14 天用 `EXPECTED_BASELINE_FEATURES`（刻意排除通风开度等内源执行量）训练 Ridge 期望基线并冻结权重（前 14 天训练 R² = `0.9197`）；第 14–28 天为干净参考校准窗（得到 `μ_ref = -0.150 kWh`、`σ_ref = 3.567 kWh`、静态保形阈值 `q_static = 3.706 kWh`）；**第 28–42 天（14 天 = 336 h）为严格留出纯净测试段**，任何阈值参数都没在该段上调过优；第 42–72 天注入人工持续偏移。

**1. 纯净留出段虚警表现（名义 `α = 0.10`）与 ARL0 核验**

- 在线滚动保形（`W = 336 h` 滚动窗，严格只用 `t` 之前残差，等价 `shift(1)`，预热期 48h 内不输出阈值）：纯净留出段经验 FPR = **`11.61%`**（偏离名义 `10%` 达 `1.61` 个百分点）；静态保形经验 FPR = **`12.80%`**（偏离 `2.80` 个百分点）。两者略超 10% 源于有限窗分位数估计误差与温室残差非平稳/重尾。
- 单点 `Z > 3.5` 在纯净留出段误报 **`0` 小时**；代表配置 Page CUSUM（`target_shift_sigma = 0.8` → `k_slack = Δ/(2σ) = 0.40`，`h = 6.5`）在纯净留出段出现 **`2` 次独立报警事件**（信号激活仅 `7` 小时，持续越限按上升沿只计 1 次事件）。
- **Page CUSUM 递推与 ARL0 交叉核验**：`C_0 = 0`，`C_t = max(0, C_{t-1} + z_t − k)`，`z_t = (r_t − μ_ref)/σ_ref`，`C_t ≥ h` 报警。`ARL0` 用离散状态马尔可夫链解线性方程 `(I − Q)L = 1`（`m=500` 个非吸收状态，`Z = v − s + k` 阈值，吸收概率留在吸收态不做行归一化）与独立向量化蒙特卡洛互相验证：
  - 当前配置 `k=0.4, h=6.5`：马尔可夫链 ARL0 = **`1404.0 h`**，蒙特卡洛 ARL0 = **`1396.1 h`**（相对差 `-0.56%`，0 截断删失）。
  - 参考配置 `k=0.5, h=5.0`：马尔可夫链 ARL0 = `926.2 h`，蒙特卡洛 ARL0 = `943.5 h`（相对差 `+1.88%`）。
  - **理论 vs 实际的重要发现**：`i.i.d. N(0,1)` 假设下 ARL0 约为 1404h，但真实残差具有自相关和时段聚集性，纯净留出段实测独立报警间隔约 `336 / 2 ≈ 168.0 h`（按 14 天窗计为 `2` 次事件）——**高斯 i.i.d. 理论严重低估了自相关序列的误报频率**，因此下方直接给出 `(k, h)` 参数前沿表，让使用者按可接受的误报预算选参，而不是只看理论 ARL0。

**2. 持续效率退化注入对比（第 42 天起 24h 爬升后维持 30 天）**

| 注入持续漂移 | CUSUM 首达延迟 | 在线保形首达延迟 | 单点 3.5σ 首达延迟 | CUSUM 30 天报警小时 | 静态保形 30 天报警小时 | 在线保形 30 天报警小时 | 在线保形窗饱和后(第15–17天)报警小时 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4% | 62.0 h | 6.0 h | 未检出 h | 125 h | 135 h | 70 h | 3 / 72 h |
| 6% | 62.0 h | 6.0 h | 未检出 h | 268 h | 160 h | 83 h | 6 / 72 h |
| 8% | 61.0 h | 6.0 h | 未检出 h | 636 h | 176 h | 85 h | 5 / 72 h |

> 注：“首达延迟”定义为注入起点后**第一个出现单小时信号的小时**（不包含未来信息，纯事后统计）。在线/静态保形 6h 首达只是某个小时偶然超过分位数阈值，并不代表持续锁定故障；判断持续效率退化监测能力必须同时看“30 天累计报警小时”和“窗饱和后报警小时”。

![在线保形与 CUSUM 持续漂移对比](docs/images/06_online_conformal_vs_cusum_drift.png)

**3. 因果机理与结论（技术结论）**
- **单点 `3.5σ` 对慢漂移完全失明**：三种幅度（4%/6%/8%）在 30 天（720h）内报警小时均为 **`0 h`**，30 天内从未检出——因为单点阈值要求一小时冲高 3.5 倍残差标准差，而慢漂移是每小时只多耗一点点、持续几百小时。
- **在线滚动保形存在“基线吸收盲区”**：它前 3 天（校准窗里还残留大量历史干净样本）报警相对多一些（如 6% 漂移前 72h 报警 `14` h）；但到了第 15–17 天，长度 `W=336h`（恰好 14 天）的滚动窗已被漂移后样本 **100% 替换**，阈值整体抬升贴合新能耗水平，72h 报警跌至 **`6` h**（日均 `2.00 h` vs 名义 `α=10%` 理论 `2.40 h`）——**它把设备效率劣化“适应”成了新常态**。在线保形擅长跟踪季节/工况引起的正常基线迁移、抓瞬时离群点，但不能单独用来监测慢性能效退化。
- **固定参考 Page CUSUM 靠“微证据积分”持续锁定**：不要求单小时冲得高，而是把每小时高出干净参考 `μ_ref` 的微弱残差扣除松弛 `k` 后不断累加；6% 漂移下 30 天报警 **`268` h**（约为在线保形 `83` h 的 `3.2` 倍，为单点阈值的无穷倍），8% 漂移下达 `636` h。
- **不隐藏误报代价的 `(k, h)` 前沿**（若现场不能容忍误报，可把 `h` 从 `6.5` 上调到 `8.0`）：

| target_shift_sigma | k_slack | h | i.i.d. 马尔可夫链 ARL0 | 纯净期 14 天独立误报次数 | 4% 漂移 30 天报警小时 | 6% 漂移 30 天报警小时 | 8% 漂移 30 天报警小时 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.6 | 0.3 | 5.0 | 197 h | 6 次 | 315 h | 650 h | 671 h |
| 0.6 | 0.3 | 6.0 | 377 h | 7 次 | 286 h | 639 h | 663 h |
| 0.8 | 0.4 | 6.5 | 1399 h | 2 次 | 125 h | 268 h | 636 h |
| 1.0 | 0.5 | 8.0 | 18708 h | 0 次 | 29 h | 79 h | 209 h |

- **工程组合建议**：生产级温室预警应“双轨并行”——用**在线保形**管“工况自适应的瞬时异常”（抗季节变化、保稳态 FPR），用**冻结参考的 Page CUSUM（或 CUSUM + 定期在确认无故障时段重锚定）**管“慢性效率劣化”，并把 `k, h` 标定在独立干净验证段上。

### 11.4 复现命令

```bash
python scripts/export_causal_dml_deepening.py           # 完整重算 DML Monte Carlo + 漂移基准并刷新本节与 PNG（约 40–60 秒）
python scripts/export_causal_dml_deepening.py --check   # 纯标准库离线核验 JSON / README / PNG / 内部恒等式（<1 秒）
```

核心代码位于 `greenhouse_lens/analytics/causal_drift.py`（不依赖 streamlit/scipy，仅用 numpy/pandas/scikit-learn/threadpoolctl/标准库），单元与性质测试位于 `tests/test_causal_dml_causal_drift.py`。
<!-- CAUSAL_DML_SECTION_END -->

<!-- WEATHER_NORM_SECTION_START -->
## 气象归一化与 HDD/CDD 度日节能归因（IPMVP Option C 统计口径）

> **数据声明**：合成演示数据（内置物理启发生成器，非田间实测电表）。压力测试场景为显式注入节能率 η_true 的合成实验，目的仅为验证模型在已知真值下的恢复精度，**不是田间实测节能承诺**。计算核心位于 `greenhouse_lens/analytics/weather_normalization.py`（纯 NumPy/pandas 闭式最小二乘 `np.linalg.lstsq`，核心包不 import streamlit/plotly），结果单一事实源为 `docs/weather_normalization_results.json`。

### 方法公式与口径假设（与代码逐行对应）

- **度日定义**（逐小时计算）：采暖度时 `HDD_t = max(0, T_heat − T_out,t)`，制冷度时 `CDD_t = max(0, T_out,t − T_cool)`，默认平衡温度 `T_heat=18°C`、`T_cool=24°C` 且强制 `T_heat < T_cool`（否则两列同小时重叠不可识别，抛 `ValueError`）。
- **基线回归模型**：`E_t = α + β_H·HDD_t + β_C·CDD_t + Σ_{h=1..23} δ_h·1[hour=h] + γ·1[周末] + ε_t`。斜率 `β_H`、`β_C` 单位 `kWh/°C`（逐小时电量对度时温度差回归；小时度日值除以 24 即 °C·day 口径的换算因子在日均 ×24 中闭合）。
- **防“节能被截距吸收”**：基线模型**只用基线期 A 拟合**，绝不把报告期 B 的能耗放进回归。报告期重放日均基线能耗 `E_base(B) = 24·mean_{t∈B}(ŷ_base(t))`（用 B 的实际温度与 B 的时间戳预测，排程哑变量在 B 内逐时取值）。
- **严格对账桥（日均 kWh/day，节能为正）**：

\[ \underbrace{E_{A,\mathrm{meas}} - E_{B,\mathrm{meas}}}_{\text{朴素节能}} = \underbrace{E_{\mathrm{base}(B)} - E_{B,\mathrm{meas}}}_{\text{气象归一化节能}} + \underbrace{E_{A,\mathrm{meas}} - E_{\mathrm{base}(B)}}_{\text{气象桥余项（天气帮忙省/多耗）}} \]

- **双分母口径如实区分**：**工程气象归一化节能率** `saving_norm_pct = Saving_norm / E_base(B)`（分子分母同处报告期气象工况，避免寒潮使 B 基线本身变大而虚增节能率）；另提供统一以基线期 A 实测能耗为分母的 `saving_norm_pct_on_base_a` 与 `weather_saving_pct_of_base_a`，三者严格相加（残差 `<1e-12`）。排程与周末分布差异另以 `schedule_shift_diagnostic_kwh_per_day` 单列，报告期温度超出基线温度包络小时占比 `temp_extrapolation_post_share_pct` 作为外推风险预警。

### 内置合成温室数据实跑结果（前后等长自然日切分）

- 基线期：`2026-01-10` 至 `2026-01-31`（528 小时，平均外温 -3.09°C，日均 HDD 21.09、CDD 0.00）
- 报告期：`2026-02-01` 至 `2026-02-23`（552 小时，平均外温 -3.05°C，日均 HDD 21.05、CDD 0.00）

| 指标 | 实跑数值 |
| --- | ---: |
| 基线期实测日均能耗（kWh/d） | 929.15 |
| 报告期实测日均能耗（kWh/d） | 925.27 |
| 报告期气象下基线模型重放日均能耗（kWh/d） | 928.58 |
| 采暖斜率 β_HDD / 制冷斜率 β_CDD（kWh/°C） | +1.3725 / +0.0000 |
| 基线训练 R² / RMSE（kWh/h） | 0.8899 / 6.90 |
| 朴素节能率（分母为 A 期实测） | +0.42%（+3.87 kWh/d） |
| **气象归一化节能率（分母为报告期基线重放）** | **+0.36%**（+3.31 kWh/d） |
| 气象桥余项（同 kWh/d 对账） | +0.57 kWh/d（残差 0.00e+00） |
| 报告期温度超出基线包络小时占比 | 0.18% |

![HDD/CDD 度日拟合与节能桥](docs/images/07_weather_normalization_hdd_cdd_bridge.png)

### 已知真值合成压力测试：朴素对比为什么会骗人

| 压力场景（合成演示） | 显式注入真实节能率 | 朴素节能率（未归一化） | 气象归一化节能率 | kWh/d 对账残差 |
| --- | ---: | ---: | ---: | ---: |
| 无节能·暖冬假象（η_true=0%，B期偏暖+4°C） | 0.0% | +22.65% | -0.32% | 0.0e+00 |
| 真节能15%·寒潮掩盖（η_true=15%，B期偏冷−4°C） | 15.0% | -1.30% | +15.22% | 0.0e+00 |
| 真节能10%·暖冬高估（η_true=10%，B期偏暖+4°C） | 10.0% | +30.39% | +9.71% | 0.0e+00 |

可以看到：暖冬无改造时朴素对比把天气红利误报为 **22.65% 的“节能”**，而气象归一化节能率回落到 **-0.32%（≈0）**；寒潮叠加 15% 真节能时朴素对比甚至显示 **-1.30%（能耗反升假象）**，气象归一化恢复至 **15.22%**；暖冬叠加 10% 真节能时朴素虚高至 30.39%，归一化为 9.71%。残余零点几个百分点的偏差来自合成测量噪声的样本均值抽样误差，而非模型公式偏差（注入 η 后能耗按乘法缩放，基线斜率固定，抽样误差项与基线规模成正比）。

![合成压力测试恢复精度](docs/images/08_weather_normalization_stress_recovery.png)

### 运行界面、导出与一键复现

- 界面入口：`streamlit run app.py` → 侧边栏 `02 能耗归因` → **B. 气象归一化与节能归因（HDD/CDD）**。支持调节采暖/制冷平衡温度、自动等长切分或指定日期切分，支持切换内置合成注入对照实验，导出 CSV / Excel。
- 模型局限与适用边界：① 线性度日回归属于 IPMVP Option C 统计相关模型，要求基线期覆盖足够冷暖温度区间，基线 R² 低或外推占比高时结论可靠性下降；② 固定排程用小时/周末哑变量控制，但非线性设备启停阈值、室内设定点主动改变属于残余混杂；③ 外部 CSV 若电量列非逐小时 kWh（如 15min 电量）需先换算成小时电耗或把窗口平均×时段小时数，本模块 `×24` 日均口径以逐小时 kWh 为约定。

```bash
python scripts/export_weather_normalization.py          # 重算 JSON + 07/08 PNG + README 本节
python scripts/export_weather_normalization.py --check  # 纯标准库离线对账（秒级，无需重训）
pytest tests/test_weather_normalization.py -q            # 单元测试（手算/注入恢复/非前瞻/UI）
```

**同源校验串**：
- 内置合成温室数据前后等长切分：基线期日均 929.15 kWh/d、报告期日均 925.27 kWh/d，朴素节能率 0.42%、气象归一化节能率 0.36%
- 内置数据基线度日斜率：采暖 β_HDD = 1.3725 kWh/°C、制冷 β_CDD = 0.0000 kWh/°C，基线拟合 R² = 0.8899，桥恒等式残差 0.00e+00 kWh/d
- 暖冬无节能压力测试（注入 η=0.0%）：朴素节能率虚报 22.65%，气象归一化节能率回落至 -0.32%
- 寒潮节能压力测试（注入 η=15.0%）：朴素节能率被低温掩盖至 -1.30%，气象归一化节能率恢复至 15.22%
- 暖冬节能压力测试（注入 η=10.0%）：朴素节能率虚高至 30.39%，气象归一化节能率回落至 9.71%
<!-- WEATHER_NORM_SECTION_END -->

<!-- OPEN_METEO_CASE_SECTION_START -->
## 真实公开气象实证：沈阳 ERA5 采暖季节能归因（Open-Meteo + 演示负荷模型）

> **数据口径声明**：气象为公开真实 ERA5 再分析（Open-Meteo，CC BY 4.0）；负荷为明确标注的演示物理负荷模型（非实测温室电耗）。气象来源：Open-Meteo Historical Archive API（ERA5，CC BY 4.0，坐标 41.8°N, 123.43°E），原始 URL、抓取时点与 SHA256 记录在 `data/public/open_meteo_shenyang_hourly_2022_2024.meta.json`，测试与 `--check` 全部离线读取本地缓存，无需联网。

### 核心发现（真实结果）
- **真实采暖期气象差异**：沈阳 2022/23 采暖期（11.1–次年 3.31）HDD18 = **3176.8 °C·day**（均温 -3.03 °C），2023/24 采暖期 HDD18 = **3501.0 °C·day**（均温 -5.03 °C）。2023/24 真实冬季比上一年冷 **324.2 °C·day**（采暖度日 +10.21%）。
- **注入已知改造真值（演示负荷模型）**：采暖热损失系数 `k_heat=6.5 kWh/(°C·h)`，注入围护保温改造降低采暖负荷 **12%**。在 B 期真实气象下理论日均节能真值 = **431.18 kWh/天**。
- **朴素同比的误判**：未做气象归一化的同比节能仅 **124.23 kWh/天**（表观节能率 3.71%），绝对误差 **-306.94 kWh/天**（相对真值误差 -71.2%）——冷冬把保温节能掩盖了。
- **度日归一化的还原精度**：本仓 `run_weather_normalization`（HDD/CDD 度时 + 24 小时与周末排程 OLS）给出 **434.22 kWh/天**（节能率 11.87%），绝对误差仅 **+3.04 kWh/天**（相对真值误差 +0.71%），训练 R² = **0.9481**，误差幅度较朴素同比缩小 **100.8 倍**。
- **桥式对账恒等式**：`Saving_naive = Saving_norm + Weather_effect` → `124.23 = 434.22 + (-309.99)`，浮点桥式残差 = **0.00e+00 kWh/天**（< 1e-6）。

![沈阳 Open-Meteo 真实气象采暖期度日归一化实证](docs/images/10_open_meteo_shenyang_hdd_case.png)

### 复现命令
```bash
python scripts/export_open_meteo_case.py          # 离线实跑重算 JSON / PNG / README
python scripts/export_open_meteo_case.py --check  # 纯标准库秒级一致性核验
```
<!-- OPEN_METEO_CASE_SECTION_END -->
