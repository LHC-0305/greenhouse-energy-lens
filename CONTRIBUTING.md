# 贡献指南（Contributing）

感谢关注 **Greenhouse Energy Lens**。本仓库是一个强调口径诚实与净室边界的开源演示项目，欢迎通过 Issue 与 Pull Request 改进代码、文档、测试和可视化。

---

## 1. 净室贡献红线（最重要，先看这里）

提交任何代码、文档或测试前，请确认：

1. **只提交你有权以 MIT 许可证公开的原创内容**。不要粘贴他人受版权保护的代码、未经授权的第三方内部模板或封装代码。
2. **严禁提交任何真实商业私有或第三方受限数据文件**：包括但不限于 `.csv`、`.xlsx`、`.parquet`、`.pkl`、数据库文件。单元测试里的测试数据必须在代码中用固定种子实时生成或用极小内存 DataFrame 构造（不要放二进制 fixture）。
3. **严禁提交第三方专有算法、未公开内部参数常数、受限项目专有代号或他人私有项目名**。涉及上述第三方专有标识，测试会按动态拼接方式扫描仓库文本文件，命中即拒绝合并。
4. **严禁提交密钥与个人隐私**：`.env`、`secrets.toml`、API Key、Token、私钥、个人邮箱密码、本机用户目录绝对路径都不得出现。测试数据路径一律用 pytest 的 `tmp_path` 或 `pathlib.Path` 相对路径。
5. **标签防泄漏是硬约束**：不得把 `synthetic_anomaly_flag`、`synthetic_anomaly_type` 加入任何模型的特征列表；也不得为了让指标好看而在外部 CSV 路径里伪造 `is_synthetic=True` 或静默回退合成数据。
6. 如果你误把数据或密钥提交进了自己 fork 的某个 commit：**不要只再 commit 一个删除它们的 commit**（历史里仍然存在，且 PR 页面仍可能通过 commit hash 访问）。请从干净分支重新整理你的提交并强推自己的 fork 分支，或联系维护者协助处理；若密钥已推送公网，**立即吊销并轮换该密钥**。

---

## 2. 本地开发环境搭建

环境要求：**Python ≥ 3.11**（推荐 3.11 或 3.12）。

```bash
# 克隆你自己的 fork 后进入目录
git clone https://github.com/<你的用户名>/greenhouse-energy-lens.git
cd greenhouse-energy-lens

# 创建虚拟环境
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 安装运行 + 开发依赖（requirements-dev.txt 已包含 -r requirements.txt）
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt

# 可选：以可编辑模式安装包（提供 gel-generate-data 命令）
python -m pip install -e . --no-deps
```

---

## 3. 提交前必跑的检查命令

项目使用 Ruff 负责 lint 与格式化，pytest 负责测试。CI 会严格执行以下检查，请提交 PR 前在本地跑通：

```bash
ruff check .
ruff format --check .
pytest -q
```

如果你只想先快速验证某个模块：

```bash
pytest tests/test_generator_and_schema.py -q
pytest tests/test_privacy_boundary.py -q
```

### Ruff 配置约定

- 行宽上限 `line-length = 100`，忽略 `E501`（长字符串说明不强制折行，但代码行尽量短且可读）。
- 启用规则集：`E4, E7, E9, F, I（isort 导入排序）, UP（现代 Python 语法升级）, B（bugbear）, SIM（简化写法）`。
- 目标 Python 版本：`py311`（允许使用内置泛型 `list[str]`、`X | None` 联合类型等现代语法，文件统一写 `from __future__ import annotations`）。

---

## 4. 添加或修改功能时的工程规范

### 4.1 核心计算层（`greenhouse_lens/data`、`analytics`、`alerts`）

- **不 import `streamlit`**，保持纯 Python 函数或 `dataclass` 返回结构。
- 输入 DataFrame 若需要清洗或排序，先 `copy()` 或返回新表，不修改调用方传入对象（纯函数可预测性）。
- 模型输入特征必须引用 `config.py` 或特征白名单常量，并通过 `assert_no_ground_truth_leakage` 检查。
- 新增或修改模型参数、默认阈值、公式后：
  1. 更新 `docs/methodology.md` 中对应的公式或参数表；
  2. 若影响基准数值，运行 `python scripts/evaluate_demo.py --md-out docs/benchmarks.md` 重新生成基准；
  3. 同步更新 `README.md` 第 5 节引用的新数字与解读，并注明运行环境版本。

### 4.2 数据校验层（`data/schema.py`）

- 所有“替用户做了清洗/填补/默认值/剔除”的行为都必须写入 `ValidationReport.warnings` 或 `stats` 中可读的字段，**不允许静默修改用户数据口径**。
- 会导致指标、单位或物理意义严重失真的问题放入 `errors` 并返回 `(None, report)`，不做猜测性强救（例如通风 0–1 与 0–100 混淆给出提示而不是替用户乘 100，因为有些传感器确实只开 1%）。

### 4.3 预警与处置（`alerts/service.py`）

- 风险分与严重度阈值改动属于面向用户的规则变更，必须在 PR 描述中给出理由，并同步修改 `docs/methodology.md` 第 5 节与界面上的解释文案。
- 任何人工处置功能都必须保持“仅人工记录、不下发现场控制指令”的边界。

### 4.4 Streamlit 视图层（`ui/`、`app.py`）

- 新图表统一在 `viz/charts.py` 中封装并通过 `ui/common.py` 的 `show_chart` 渲染（保证来源水印与主题一致）。
- 新增页面必须在 `ui/common.py` 的 `PAGE_LABELS` 与 `app.py` 的 `PAGE_RENDERERS` 同步注册（`app.py` 有启动断言保护）。
- 凡是与底层数据源绑定的会话状态，要纳入 `dataset_key` 变化时的清理逻辑，防止不同种子或不同上传文件之间串数据。

---

## 5. 测试要求

- 新增核心函数：必须配套单元测试，覆盖正常路径、参数边界（抛 `ValueError`）和空表/退化输入。
- 新增或修改外部 CSV 规则：必须测试“该拒绝的拒绝、该披露的写进 warnings、真值列被剥离、外部 `is_synthetic` 强制为 False”。
- 修改 UI 交互：在 `tests/test_app_smoke.py` 补充或更新 `AppTest` 用例。
  - 注意 `AppTest` 测试已在 `tests/conftest.py` 中做了重型库预热与 `threadpool_limits` 限流；编写新测试时请复用 `app_at` fixture，并给首次 `.run()` 留出合理超时，不要用默认 3 秒硬跑冷导入。

---

## 6. Git 提交与分支规范

- 分支命名：
  - 功能：`feat/short-description`
  - 修复：`fix/short-description`
  - 文档：`docs/short-description`
  - 重构/测试：`refactor/...`、`test/...`
- 提交信息采用轻量 **Conventional Commits** 格式（中文或英文描述均可）：
  - `feat(anomaly): add optional seasonal quantile baseline`
  - `fix(schema): report remaining missing values before dropping rows`
  - `docs(readme): clarify synthetic evaluation boundary`
- 一个 PR 聚焦一件事，避免把大规模无关格式化、功能改动和数据口径调整混在同一个 PR 中。
- PR 描述建议写清四部分：**做了什么改动 / 为什么改 / 如何测试的（贴测试命令与结果）/ 是否影响 README 中的基准数字或开源边界**。

---

## 7. 报告 Bug 与提建议

提 Issue 时请尽量包含：

- 运行环境（操作系统、Python 版本、`pip list` 中 streamlit / pandas / numpy / scikit-learn 的版本号）。
- 数据来源类型：**内置合成数据**（注明 preset / days / area / seed）还是 **外部 CSV**（外部数据请勿上传含隐私或受限的原始文件，请用代码生成最小可复现脱敏样例）。
- 完整报错堆栈或可复现步骤，以及你期望的结果与实际结果的差异。

安全相关漏洞请不要直接公开披露，按 [`SECURITY.md`](SECURITY.md) 处理。
