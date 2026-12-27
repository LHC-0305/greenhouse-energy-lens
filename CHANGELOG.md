# Changelog

本项目的所有重要变更记录在此文件中。

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循语义化版本思路（演示项目在 `0.x` 阶段接口与默认参数仍可能调整）。

---

## [0.2.0] - 2026-12-26

完善开源工程可复现性：新增可复算基准快照、中文静态结果图、多表导出与离线 HTML 报告，核心与界面保持分离。

### Added

- 新增 `greenhouse_lens/benchmark.py` 与 `scripts/export_readme_figures.py`：统一计算三预设 KPI/守恒、异常检测、Ridge 归因与反事实推演，导出 4 张中文静态图（`docs/images/*.png`）、`docs/benchmark_results.json` 与 `docs/benchmarks.md`；`--check` 支持秒级离线核验 README 数字与图件一致性（纳入 CI 与单元测试）。
- 新增 `greenhouse_lens/plots.py`：自动选择系统中文字体（Windows 微软雅黑 / Linux Noto Sans CJK 等）的 Matplotlib 静态图；外部数据无分项电表时自动降级为日电量柱状图，无注入真值时自动切换为各方法标记小时数而非编造 P/R/F1。
- 新增 `greenhouse_lens/reporting.py` 与 `greenhouse_lens/export_service.py`：多工作表 Excel 导出（防公式注入、非法表名清洗去重、冻结首行、不含合成事后标签列）、逐时检测明细 CSV、自包含离线 HTML 报告（内嵌 base64 图，HTML 转义防 XSS，无时钟时间戳保证同输入字节一致）。
- UI `05 情景推演与数据` 下载中心新增多表 Excel、逐时检测明细 CSV、勾选按需生成的自包含 HTML 报告；支持样本 <96 h 无归因或外部无真值时正常导出。
- 新增 `examples/quickstart_energy_attribution.py` 与 `examples/anomaly_detection_and_alerts.py`：全部导出仅写系统临时目录并在退出时自动清理，不在仓库遗留任何 CSV/XLSX。
- 新增测试 `tests/test_export_and_handcheck.py` 与 `tests/test_readme_consistency.py`：手算对账、导出安全与回读、CJK 缺字告警检查、公开函数 docstring 检查、examples 子进程实跑与 UI 导出 AppTest。

### Changed

- 版本号升级至 `0.2.0`（`pyproject.toml` 与 `greenhouse_lens/config.py` 同步）；新增依赖 `matplotlib>=3.8,<4`、`openpyxl>=3.1,<4`。
- `Dockerfile` 与 GitHub Actions CI 安装 `fonts-noto-cjk`，保证 Linux 容器/CI 中静态图中文标签不缺字；CI 增加 `python scripts/export_readme_figures.py --check`。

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
