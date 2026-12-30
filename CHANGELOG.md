# Changelog

本项目的所有重要变更记录在此文件中。

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循语义化版本思路（演示项目在 `0.x` 阶段接口与默认参数仍可能调整）。

---

## 2026-12-30

- 新增境外温室非能耗管线沙箱 `greenhouse_lens/analytics/external_sandbox.py`（D-03 温湿-CO₂ 状态转移与 `u_heat` 代理量测试、D-05 空间梯度与 30/22 °C 迟滞告警测试），自拉取脚本 `scripts/fetch_greenhouse_sandbox_data.py` 与官方 SHA-256 锁定，`energy_measured=false` 与 `climate_zone != Shenyang` 三方硬锁；README 补充禁止校准边界、寒区实测供暖能耗开放数据排查结论与已评估未采用清单；numpy 依赖上限收紧为 `<2.7` 并在 numpy 2.6.0（含 pandas 3.x / pyarrow 26）干净环境下全量测试验证。

## [0.1.0] - 2026-12-25

首个开源净室演示基线版本。

### Added（新增）

- **净室合成数据引擎**（`greenhouse_lens/data/generator.py`）
  - 3 个季节预设（冬季供暖、春秋过渡、夏季降温），简化热平衡与一阶热惯性模型（等效 `HEAT_PUMP_COP=2.6`、`COOLING_COP=3.1`），所有电量为电表侧等效 kWh。
  - 6 个分项电耗严格求和得到总电量，默认注入 6 类不重叠时段异常（共 35 小时）并记录仅供事后评分的合成真值标签。
- **外部 CSV 严格校验层**（`greenhouse_lens/data/schema.py`）
  - 8 必需列、6 分项整组可选与总表一致性校验、范围校验（负值、通风 0–100 提示、负辐射）、混合时间格式解析去重、最多连续 3 个插值并披露剩余剔除行、可选列默认值披露、非整点间隔警告不重采样。
  - 强制剥离外部上传的 `synthetic_anomaly_*` 列、强制 `is_synthetic=False`；校验失败绝不静默回退内置合成数据。
- **归因与 KPI 模块**
  - `analytics/attribution.py`：Ridge（`alpha=4.0`）加性归因；时间后 20% 留出 R²/MAE/RMSE 与训练内 5 折 TimeSeriesSplit；留出集组别置换重要性（`hour_sin`/`hour_cos` 同排列）；全量重拟合瀑布桥接含“未解释残差”闭合项；`simulate_counterfactual` 反事实推演与越出训练范围（OOD）行占比提示。
  - `analytics/kpis.py`：确定性 KPI、分项构成核算、日汇总、典型小时曲线与温度舒适区间占比。
- **异常检测模块**（`analytics/anomaly.py`）
  - 领域规则阈值（离排程补光、不利温差高通风、设定切换缓冲期后室温偏差）。
  - 外生特征 HGB（`loss="absolute_error"`）期望基线（不含通风开度以防自掩盖）+ 右移 1h 滚动中位数中心 + 全局 MAD 尺度（带下限）+ 3h 恒值检查。
  - 加入 `residual_kwh` 上下文特征的孤立森林（`n_jobs=1`）与 sigmoid 强度映射。
  - `vote` / `any` / `all` 三档透明投票融合；合成真值只在预测完成后读取，外部数据指标为 `NaN`。
  - 模型拟合段使用 `threadpool_limits(limits=2)` 控制 OpenMP 线程争抢。
- **预警中心**（`alerts/service.py`）
  - 连续/指定间隔异常小时聚合为事件、稳定时间序 ID（按风险降序展示）、启发式风险指数（非概率）与严重度、6 类启发式事件分类与证据/巡检建议生成。
  - 会话内处置状态（`待确认` / `跟进中` / `已关闭`）、跟进人与备注纯函数更新、处置台账导出；`dataset_key` 变化自动清空防跨数据集串单。
- **Streamlit 五视图交互平台**
  - `01 运行总览`、`02 能耗归因`、`03 异常检测`、`04 预警中心`、`05 情景推演与数据`。
  - 全局合成/外部数据来源横幅、所有 Plotly 图带来源水印、内嵌演示讲解要点提示、24–95 行小数据归因自动跳过与视图内提示、48 行可直接回传的格式样例 CSV。
- **CLI、启动脚本与容器化**
  - `scripts/generate_data.py`（生成 CSV + 含 SHA-256 与生成参数的 `.meta.json`、数据字典导出）与 `scripts/evaluate_demo.py`（一键复现基准 Markdown/JSON）；`gel-generate-data` 包入口。
  - `start.bat`、`start.sh`、`scripts/start_windows.ps1`、`scripts/start_unix.sh`（自动建 `.venv`，按 `requirements.txt` SHA-256 哈希决定是否重装依赖）与 `run_app.py`。
  - 非 root `Dockerfile`（`appuser`，端口 8501，`/_stcore/health` 健康检查）与 `.dockerignore`。
- **测试、CI 与开源文档**
  - 单元测试（生成器、schema、归因桥接、KPI、异常防真值泄漏、预警事件与流转）、CLI 与依赖同步一致性测试、净室防泄漏扫描测试、基于 `AppTest` 的 5 视图与 CSV 上传端到端无头测试。
  - GitHub Actions CI：Python 3.11 / 3.12 矩阵 Ruff lint + format check + pytest + CLI 冒烟；独立 Streamlit 真实服务启动与 `/_stcore/health` 检查 job。
  - 完整中文 README（含英文摘要、方法边界、可复现基准、方法边界说明）、`docs/methodology.md`、`docs/data_dictionary.md`、`docs/architecture.md`、`docs/benchmarks.md`、`docs/open_source_checklist.md`、`ROADMAP.md`、`CONTRIBUTING.md`、`SECURITY.md`。
  - MIT `LICENSE`（版权行暂为 `Greenhouse Energy Lens contributors`，发布前可替换）。

### 已知边界（非缺陷声明，而是当前设计范围）

- 所有内置性能指标均来自合成注入真值的事后评分，非现场实测效果；夏季 `night_base_load` 召回偏低是保留的真实方法局限。
- 归因属于统计相关分解而非严格因果推断；情景推演不模拟完整控制闭环反馈。
- 预警处置记录仅保存在当前会话内存中，尚未接入 SQLite 或外部数据库持久化（已列入 `ROADMAP.md` V0.2 规划，未实现）。
- 界面与处置说明当前以中文为主，完整英文界面切换列入 `ROADMAP.md` V0.2 规划，未实现。

## 2026-12-30 离线复现与测试口径说明更新

- README 快速验收与复现命令统一补充 `python3 scripts/verify_data_sources.py --check` 离线来源核验步骤。
- 明确测试函数定义数（99 个）与参数化后 pytest 收集数（115 项）的统计口径区分。
