# 架构设计文档

## 1. 设计目标与取舍

1. **净室优先于功能堆叠**：从目录、命名、特征白名单、数据标记到 Git 忽略规则与自动化测试，全部围绕“公开演示平台不携带任何第三方专有核心算法与私有实测数据”这一红线设计。
2. **核心计算与 UI 完全解耦**：`greenhouse_lens/data`、`analytics`、`alerts` 不 import `streamlit`，只依赖 `numpy` / `pandas` / `scikit-learn` / `threadpoolctl`。这保证了：
   - 核心算法可以在普通 Python 进程、Jupyter Notebook、CLI 或 `pytest` 中毫秒级调用与测试；
   - 未来若更换前端（如 FastAPI + Web 前端、桌面端），核心层原样复用。
3. **根级包布局（而非 `src/` 布局）**：包目录 `greenhouse_lens/` 直接位于仓库根下。Streamlit 执行 `streamlit run app.py` 时会将脚本所在目录加入导入路径，因此**克隆即用、无需先 `pip install -e .`**。同时 `pyproject.toml` 也完整声明了 `packages` 与 `gel-generate-data` 入口点，支持可选的 `pip install -e .` 安装模式。
4. **诚实的失败与降级，不伪造成功**：
   - 外部 CSV 校验失败：展示错误与样例下载按钮，`st.stop()` 终止后续视图渲染，绝不静默切回内置合成数据。
   - 外部数据无真值标签：Precision/Recall 等指标填 `NaN` 并隐藏合成指标卡片，而不是填 0。
   - 24–95 行小数据：不拟合需要 ≥96 行的 Ridge 归因，归因视图与情景视图各自渲染明确的说明提示，其余页面照常工作。
   - 无完整 6 分项列：不绘制虚构的分项构成图，只基于总电量与外生变量分析。

---

## 2. 分层架构与数据流

```text
                        ┌─────────────────────────────────────────┐
                        │ app.py (Streamlit entry, main())        │
                        │ - st.set_page_config / 侧边栏控件        │
                        │ - @st.cache_data 缓存包装               │
                        │ - 数据源分支 + dataset_key 会话隔离      │
                        └────────────────────┬────────────────────┘
                                             │
          ┌──────────────────────────────────┴──────────────────────────────────┐
          ▼                                                                     ▼
┌───────────────────────────┐                                     ┌───────────────────────────┐
│ 内置合成分支              │                                     │ 外部 CSV 上传分支         │
│ data/generator.py         │                                     │ _parse_csv_bytes          │
│ generate_synthetic_data() │                                     │  (utf-8-sig → gb18030)    │
│ is_synthetic=True         │                                     │ data/schema.py            │
│ + 事后真值列              │                                     │ validate_and_prepare_*()  │
└─────────────┬─────────────┘                                     │ is_synthetic=False        │
              │                                                   │ 剥离真值 + 清洗披露       │
              │                     校验失败 → st.stop() ◄────────┤ report.ok == False        │
              │                                                   └─────────────┬─────────────┘
              ▼                                                                 ▼
      raw_source (统一标准列 + 派生列；attribution 在 len<96 时为 None)
              │
              ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ 核心计算层（纯函数 / 数据类，不依赖 Streamlit）                             │
│  • analytics/anomaly.py      run_anomaly_detection(df, DetectorConfig,      │
│                             RuleThresholds) -> DetectionResult              │
│  • analytics/attribution.py  fit_driver_attribution(df, ...) -> AttrResult  │
│  • analytics/kpis.py         compute_kpis / end_use_summary / ...           │
│  • alerts/service.py         group_alert_events / ensure_alert_records /    │
│                             apply_alert_update / ...                        │
└───────────────────────────────────┬─────────────────────────────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ ui/context.py : AppContext                                                  │
│  - 持有 raw_source、detection、attribution、source_kind、source_note、       │
│    dataset_key、analysis_start / analysis_end_exclusive、import_report 等   │
│  - display_df：按展示日期范围过滤；positions_in_full：映射回全量行位置      │
└───────────────────────────────────┬─────────────────────────────────────────┘
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ ui/views/ (5 个页面渲染函数 render(ctx)) + ui/common.py + viz/charts.py      │
│  01 overview.py         运行总览（KPI、分项、日曲线、环境联动）             │
│  02 attribution_view.py 能耗归因（构成核算 + Ridge 驱动归因 + 瀑布）        │
│  03 anomaly_view.py     异常检测（三法对比、融合、重叠、分类召回、导出）    │
│  04 alerts_view.py      预警中心（事件列表、风险回放、会话内处置表单）      │
│  05 scenario_data.py    情景推演与数据（反事实、OOD、CSV 导入报告、字典）   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 模块职责边界

| 包/模块 | 职责 | 关键约束 |
| --- | --- | --- |
| `config.py` | 全局常量、中英文标签、特征白名单、3 个季节预设、融合策略、`DATA_DICTIONARY` | 不含任何个人路径、专有参数或数据文件名依赖 |
| `data/generator.py` | 模拟气象、设定、排程、热惯性室温、6 分项电耗、6 类异常注入 | 固定随机种子可复现；分项之和严格等于总电量；`COP` 常数公开写在模块顶部 |
| `data/features.py` | 派生特征计算与特征矩阵组装 | `driver_frame` 主动拒绝内源后验变量（室温、总/分项电量）进入归因白名单；全部模型输入过 `assert_no_ground_truth_leakage` |
| `data/schema.py` | 外部 CSV 校验、清洗、`ValidationReport`（`ok/errors/warnings/stats`） | 不改用户原 DataFrame（先 `.copy()`）；所有填补/剔除/默认值动作写入 `warnings` 或 `stats`；强制 `is_synthetic=False` |
| `analytics/anomaly.py` | 三法独立检测、投票融合、事后评分数据类 `DetectionResult` | `threadpool_limits(limits=2)` 限制 OpenMP 线程过度争抢；真值列只在预测完成后读取 |
| `analytics/attribution.py` | `AttributionResult`、`CounterfactualResult`、`ScenarioDelta` | 评估模型（留出集拟合）与展示/推演模型（全量重拟合）分开存储，文档与界面明确区分 |
| `alerts/service.py` | 事件聚合、风险分、启发式分类、处置记录纯函数 | 状态与备注处理不依赖 `st.session_state`，便于纯函数测试和复用 |
| `viz/charts.py` | 所有 Plotly Figure 工厂 | 统一 `_style_fig` 模板附带 `source_note` 水印注释（图上就能看清“合成演示”或外部 sha 标识，截图外传也不会丢失来源） |
| `ui/common.py` | CSS、来源横幅、讲解要点 expander、DataFrame/Chart 包装、CSV 导出与 48 行模板 | `SYNTHETIC_BADGE`（绿）与 `EXTERNAL_BADGE`（橙）视觉区分；展示表格默认 `hide_index=True` |
| `app.py` | 页面编排、侧边栏参数、缓存、会话生命周期 | `PAGE_RENDERERS` 与 `PAGE_LABELS` 启动即断言键集合一致，防止导航与字典失配 |

---

## 4. 缓存、状态与性能设计

### 4.1 `@st.cache_data` 缓存粒度

`app.py` 定义了 4 个缓存函数：

1. `_cached_synthetic(preset, days, area_m2, seed)`：仅当合成参数改变时重新生成时序。
2. `_cached_detection(df, config, thresholds)`：输入 `df` 与冻结的 dataclass `DetectorConfig`（`frozen=True`，可哈希）与 `RuleThresholds`（`frozen=True`）。切换页面、调整展示日期范围、填写预警备注、改归因粒度**都不会触发异常检测重跑**。
3. `_cached_attribution(df, heating_balance, cooling_balance, seed)`：同理，与展示日期筛选、预警交互解耦。
4. `_parse_csv_bytes(file_bytes)`：按文件字节缓存解析结果（避免每次 rerun 重复 CSV 解码），随后每次 rerun 执行轻量 schema 校验（常规 1000 行毫秒级）。

Streamlit 的 `st.cache_data` 默认按调用参数值序列化哈希，函数返回的是序列化副本，因此各视图修改返回的 DataFrame 不会污染缓存中的对象。

### 4.2 会话状态键生命周期

| 键 | 作用域 | 重置策略 |
| --- | --- | --- |
| `nav_page` | 当前导航页 | 用户点击侧边栏 radio 更新；切换页面不丢底层模型缓存 |
| `date_span_bounds` / `analysis_date_range` | 展示时段筛选 | 当底层数据 `min_date, max_date` 改变时自动清除旧筛选并重设为完整范围 |
| `alert_dataset_key` / `alert_records` / `alert_selected_id` | 预警处置记录 | `dataset_key` 变化时全部清空；用户也可在预警页点击“重置当前会话全部处置记录” |
| 表单控件（`form_status_*`, `form_owner_*` 等） | 单事件表单 | 带事件 ID 后缀的 `key` 隔离，避免切换事件时串填备注 |

### 4.3 线程与 CPU 争抢控制

- `IsolationForest` 显式 `n_jobs=1`。
- `HistGradientBoostingRegressor` 在拟合和预测时默认使用 OpenMP 多线程；在核数多或同时运行其他计算任务的机器上，OpenMP 线程池如果不受限会造成线程抖动（thrashing）。`anomaly.py` 与 `attribution.py` 在拟合与预测代码段使用 `threadpool_limits(limits=2)`，既不牺牲单模型精度，又保持延迟可预测。
- 在持续满负载的后台任务共用机器上，Python 冷启动导入大型库（尤其 `sklearn` 及其 C 扩展）本身可能耗时 20–30 秒。`tests/conftest.py` 的模块预热（提前 import 进主进程 `sys.modules`）是专门针对 `AppTest` 子线程共享模块表特性做的测试加速，不改变生产代码行为。

---

## 5. 安全与隐私设计

1. **上传文件不持久化、不外传**：Streamlit 内存中的 `UploadedFile` 通过 `.getvalue()` 读取字节，仅做 SHA-256 摘要（用于来源标识与缓存键）与 pandas 解析；应用代码从不把上传内容写入磁盘，也从不调用外部 HTTP 接口。
2. **密钥隔离**：`.gitignore` 明确忽略 `.env`、`.env.*`（保留 `.env.example` 例外）与 `.streamlit/secrets.toml`，同时忽略 `*.pem`、`*.key`。当前版本功能完全不需要任何密钥。
3. **净室数据隔离**：
   - `.gitignore` 全局忽略 `*.csv`、`*.parquet`、`*.feather`、`*.xlsx`、`*.xls`、`*.pkl` 以及 `data/raw/`、`data/private/`、`data/external/`、`data/generated/`。
   - 即使误把本地私有 CSV 复制到仓库目录，`git add .` 默认也不会把它加入暂存区；但**已用 `git add -f` 或提交进历史的数据不会被 `.gitignore` 撤回**，因此开源前必须按 `docs/open_source_checklist.md` 审计 Git 历史。
   - 内置净室扫描测试 `tests/test_privacy_boundary.py` 会检查仓库工作树中没有数据文件/密钥文件，也没有专有算法缩写、内部参数常数、受限项目代号或个人 Windows 用户路径字面量。
4. **不执行外部输入代码**：外部数据仅通过 `pd.read_csv` 读取，数值列 `pd.to_numeric(..., errors="coerce")`，不解析 pickle、不执行公式或脚本。CSV 导出时的公式注入防护（对以 `=`, `+`, `-`, `@` 开头的文本值做安全前缀处理）见 `ui/common.py`。

---

## 6. 为什么 `data/` 目录里只放 `README.md`

仓库的 `data/` 目录本身不放任何 `.csv` 数据文件：

- 内置数据由代码实时生成，保证 clone 后零数据依赖即可运行，同时避免 Git 仓库体积膨胀与二进制 diff。
- 任何生成的 CSV 默认写入 `data/generated/`（已被忽略），并在旁边生成 `.meta.json` 记录生成参数与哈希。
- `data/README.md` 说明本地私有数据的存放边界，并建议真实的第三方受限数据存放在**本仓库之外的私有目录**，物理隔离优于靠纪律不点 `git add`。
