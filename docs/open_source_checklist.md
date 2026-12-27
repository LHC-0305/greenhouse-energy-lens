# GitHub 开源前检查清单（发布阻塞项与验收记录）

> **用途**：本仓库在正式推送到 GitHub 公开仓库前使用。
> **核心原则**：一旦推送到公开仓库（包括公开 PR 的提交历史），任何进入过 Git 提交的数据或密钥都应视为**已公开**，事后删除当前文件并不能让它从缓存视图、fork 或第三方镜像中消失。
> **当前状态标记**：以下 `[ ]` 代表需要在正式创建远程公开仓库并执行 `git push` 之前由仓库所有者本人逐项确认。**AI 助手不会代替你勾选权属确认或执行远程发布。**

---

## 一、知识产权、数据许可与开源许可证

- [ ] **A1. 代码与数据知识产权确认**：确认代码与数据不侵犯任何第三方知识产权或商业保密义务；第三方贡献的代码片段须取得作者以所选开源许可证发布的明确授权。
- [ ] **A2. 第三方许可条款核对**：核对引入的公开气象/电力数据许可协议（如 Open-Meteo CC BY 4.0）署名要求是否已满足，开源仓库仅保留当前通用算法实现。
- [ ] **A3. 贡献者授权**：若包含外部贡献者代码，确认其同意以所选开源许可证发布，并在版本控制记录中保留干净的作者署名信息。
- [ ] **A4. 许可证选择与版权署名**：
  - 当前暂放许可证为 `LICENSE` 中的 **MIT License**，版权行为 `Greenhouse Energy Lens contributors`。
  - 决定最终许可证：若不修改，可把版权行改为你的个人署名（例如真实姓名拼音/常用昵称，不必暴露不想公开的私人身份证号类信息）或保留 contributors。
  - 若改为其他许可证（如 Apache-2.0），必须同步修改 `LICENSE` 全文、`pyproject.toml` 中的 `license = { text = "..." }` 字段，以及 `README.md` 中的许可证说明与徽章。
- [ ] **A5. Git 作者身份隐私**：推送前检查 Git 提交使用的姓名与邮箱是否为你愿意公开的身份信息。可在本仓库单独设置 GitHub 提供的隐私邮箱（noreply 地址）：
  ```powershell
  # 仅查看当前全局配置（确认显示内容）
  git config --global user.name
  git config --global user.email
  # 如只对本仓库生效设置（推荐）：
  git config user.name "<你想公开的昵称>"
  git config user.email "<你的GitHub_noreply邮箱>"
  ```
  注意：在最初本地 commit 完成后改配置，不会改变旧 commit 的作者信息；如需改首个 commit，可在首次 push 前用 `git commit --amend --reset-author` 重写本地未推送 commit。

---

## 二、阻塞项 B：净室边界与 Git 全历史审计

> `.gitignore` 只防止未跟踪文件被新加入暂存区，**不会移除已经提交进 Git 历史的数据或密钥**。`.github`、`.gitignore` 与自动化测试都只能辅助，不能替代人工核对 `git ls-files` 的输出。

- [ ] **B1. 工作区文件逐一审计**：在仓库根目录执行，确认列出的文件全部是代码、配置、文档或许可证，没有任何 CSV、Excel、Parquet、压缩包、图片中的敏感截图或配置文件：
  ```powershell
  git init -b main   # 若尚未初始化 Git（只需做一次）
  git add .
  git status --short
  git ls-files
  ```
- [ ] **B2. 确认敏感路径被忽略**：执行 `git status --ignored --short`，确认 `.venv/`、`__pycache__/`、`data/generated/`、`.pytest_cache/`、`.ruff_cache/` 等出现在忽略列表（前缀 `!!`）中，而不是出现在 `git ls-files` 中。
- [ ] **B3. 全历史文件名审计**（如果你已经做过多个本地 commit，必须查所有历史，而不只看最新工作区）：
  ```powershell
  git log --all --name-only --pretty=format: | Sort-Object -Unique
  ```
  确认历史中从未出现过 `.csv`、`.xlsx`、`.parquet`、`.env`、`secrets.toml`、`.pem`、`.key` 或私有目录下的数据文件。
- [ ] **B4. 全历史敏感字符串扫描**：以下命令中的专有缩写与内部常数特意拆成相邻字符串拼接（运行时由解释器拼回完整字符串），避免检查文档自身包含敏感字面量。直接在你的终端执行：

  **PowerShell（Windows）**
  ```powershell
  $algo = 'sa' + 'sr'
  $constVal = '23' + '.08'
  $compName = '温室能耗' + '哨兵'
  $revs = git rev-list --all
  foreach ($pat in @($algo, $constVal, $compName)) {
      $hits = git grep -n -i -e $pat $revs 2>$null
      if ($hits) {
          Write-Host "发现历史命中（模式长度 $($pat.Length)）：" -ForegroundColor Red
          $hits | Select-Object -First 20
      } else {
          Write-Host "未命中长度 $($pat.Length) 的敏感模式" -ForegroundColor Green
      }
  }
  ```

  **Bash（macOS / Linux）**
  ```bash
  for PAT in 'sa''sr' '23''.08' '温室能耗''哨兵'; do
    echo "Checking pattern length ${#PAT} ..."
    git grep -n -i -e "$PAT" $(git rev-list --all) || echo "No match"
  done
  ```
  > 若发现任何命中：在**尚未 push** 之前，最稳妥、最彻底的方案是新建一个干净目录，只拷贝经过确认的当前净室工作区文件（**不要拷贝旧 `.git` 目录**），重新 `git init` 做全新的首个 commit。这比用历史改写工具后担心残留 reflog 更可靠。
- [ ] **B5. 个人本机路径与运行痕迹检查**：搜索仓库文本中是否残留本机桌面绝对路径、用户名目录、其他私有项目的文件夹名称或临时诊断脚本（如开发期调试缓存、`.log` 文件）。
  ```powershell
  # 示例：查找 Windows 盘符绝对路径模式（只扫描已跟踪文本文件）
  git grep -n -I -E '[A-Za-z]:\\' -- '*.py' '*.md' '*.toml' '*.yml' '*.ps1' '*.sh'
  ```
- [ ] **B6. 自动化净室测试通过**：
  ```powershell
  pytest tests/test_privacy_boundary.py -q
  ```
  测试全绿并不代替 B1–B5，但能保证源码、文档、白名单和忽略规则不含已知红线项。

---

## 三、阻塞项 C：工程验收（全新环境、可一键跑、测试全绿）

- [ ] **C1. 模拟“陌生人全新克隆”测试**（最能发现“在我电脑上能跑”的问题）：
  - 把即将提交的文件（即 `git archive` 打包出来的内容，**不包含 `.venv`、不包含本地未跟踪文件**）解压到一个干净的新目录。
  - 在该干净目录里运行一键脚本（Windows：`start.bat` 或 `scripts/start_windows.ps1`；Unix：`./start.sh`）。
  - 验证它从零创建 `.venv`、安装依赖并启动成功，浏览器打开后默认就是总览页，且顶部明确显示 `合成演示数据 · 非实测`。
  - `git archive` 验证命令示例：
    ```powershell
    git add .
    git archive --format=zip -o ..\gel_clean_export.zip HEAD  # 注意：HEAD 需已有 commit
    # 或将暂存区导出（尚未 commit 时）：git checkout-index -a -f --prefix=../gel_clean_stage/
    ```
- [ ] **C2. 全量测试与静态检查通过**：
  ```powershell
  python -m pip install -r requirements-dev.txt
  ruff check .
  ruff format --check .
  pytest -q
  ```
  记录本地测试通过数与运行日期，例如：______ 个测试通过，日期：____ 年 __ 月 __ 日。
- [ ] **C3. CLI 与基准复现一致**：
  ```powershell
  python scripts/generate_data.py --help
  python scripts/evaluate_demo.py --md-out docs/benchmarks.md
  ```
  若重跑后的数值与 `README.md` 第 5 节摘录不一致（例如你修改了模型参数或特征），必须**同步更新 `README.md` 和 `docs/methodology.md` 中的数字与解读**，不能文档写一套、代码跑另一套。
- [ ] **C4. 数据字典同步**：如果修改了 `DATA_DICTIONARY`，重新执行：
  ```powershell
  python scripts/generate_data.py --dictionary-only --dictionary-out docs/data_dictionary.md
  ```
- [ ] **C5. 浏览器人工走查五个页面**：
  - 01 运行总览：切换三个季节预设、切换底部环境联动面板、确认合成横幅存在。
  - 02 能耗归因：切换“单小时 / 指定日期全天均值”、调整一个情景滑块看指标与 OOD 提示。
  - 03 异常检测：切换 `vote` / `any` / `all` 三种融合策略、修改孤立森林污染率，确认指标表格与图表同步更新。
  - 04 预警中心：填写一条处置记录保存，切换事件再切回确认仍在；点击重置确认清空；切换随机种子确认记录不串单。
  - 05 情景推演与数据：下载 48 行样例 CSV，切到“导入外部 CSV”直接回传样例，确认显示橙色外部数据横幅且能正常浏览 5 个页面；再故意上传缺列或负电量的 CSV，确认显示错误且不静默回退合成数据。
  - 外部 CSV 小样本检查：上传 24–95 行 CSV，确认归因页和情景页给提示而不报红屏异常。
- [ ] **C6. 真实运行截图（可选但强烈建议）**：
  - 如果要在 `README.md` 中加入截图，先把截图保存到 `docs/screenshots/`（例如 `overview_winter.png`、`attribution.png`、`anomaly.png`、`alerts.png`）。
  - 检查截图中**没有**浏览器书签栏个人隐私、本机用户名路径或其他窗口敏感信息。
  - **只引用真实存在的图片文件**，不要在 README 里写尚未生成的截图链接或他人仓库的徽章链接。不放截图也完全可以。

---

## 四、阻塞项 D：容器与 CI（若声称已验证则必须实测）

- [ ] **D1. Docker 实机构建与运行（如果本机已装 Docker）**：
  ```powershell
  docker build -t greenhouse-energy-lens:0.1.0 .
  docker run --rm -d --name gel-check -p 8501:8501 greenhouse-energy-lens:0.1.0
  # 等约 20–30 秒后检查：
  docker inspect --format='{{.State.Health.Status}}' gel-check
  # 浏览器访问 http://localhost:8501 确认后清理：
  docker stop gel-check
  ```
  若本机没装 Docker，不要声称“已构建验证”，只保留 README 中的标准命令并在 CI 或他人机器上验证。
- [ ] **D2. GitHub Actions 首次运行变绿**：首次推送到你自己的远程仓库后，在 GitHub 网页的 **Actions** 标签页确认 `quality-and-tests`（Python 3.11 与 3.12 两个矩阵）和 `streamlit-health-smoke` 两个 job 全部为绿色通过。

---

## 五、非阻塞但推荐（提升开源仓库专业度）

- [ ] **E1. 仓库信息**：GitHub 仓库 Settings / About 中填写简短英文或中文描述、Website（若部署了 Streamlit Community Cloud 演示链接）与 Topics（建议：`greenhouse`, `energy-management`, `anomaly-detection`, `explainable-ai`, `streamlit`, `scikit-learn`, `synthetic-data`）。
- [ ] **E2. 分支保护**：Settings → Branches → Add branch ruleset（或 Classic branch protection），针对 `main` 启用“Require a pull request before merging”与“Require status checks to pass”（勾选两个 CI job），防止后续手滑直接推坏主分支。
- [ ] **E3. 安全功能**：Settings → Advanced Security 中开启 Dependabot alerts / security updates（免费公开仓库默认可用），以及 **Private vulnerability reporting**（与 `SECURITY.md` 中的报告说明对应）。
- [ ] **E4. 发布 Release**：创建标签 `v0.1.0` 并发布 Release，发布说明直接复用 `CHANGELOG.md` 中 `0.1.0` 的要点与边界声明。
- [ ] **E5. 仓库边界与 remote 检查**：确认本地私有项目目录与本公开仓库**没有共享同一个 `.git` 目录**、没有互相配置为 remote、也没有把私有分支推到这个公开仓库（`git remote -v` 和 `git branch -a` 检查）。

---

## 六、发布前 5 分钟快速自检脚本（PowerShell）

保存前或执行 `git push` 前在仓库根目录运行以下片段（字符串同样做了拆分避免文档自匹配）：

```powershell
$ErrorActionPreference = 'Stop'
Write-Host '1) 工作树跟踪文件列表检查（人工看是否有数据或密钥）：'
git ls-files | Where-Object { $_ -match '\.(csv|xlsx|xls|parquet|pkl)$' -or $_ -match '(^|/)\.env' -or $_ -match 'secrets\.toml' }
Write-Host '（上方应当没有任何输出；若有输出立即从暂存区移除并检查历史）'

Write-Host '2) 运行净室与核心测试：'
python -m pytest tests/test_privacy_boundary.py -q

Write-Host '3) Ruff 静态检查：'
python -m ruff check .

Write-Host '4) 全量测试：'
python -m pytest -q

Write-Host '5) 远程 remote 配置（公开前通常应为空或仅指向你确认要发布的净室仓库）：'
git remote -v
```

完成后，如果你授权助手协助推送，请**明确说出**目标 GitHub 账号/仓库名、公开或私有、以及确认上述 A 组权属与许可证选项。未得到你明确指示前，助手不会替你创建远程仓库或执行 `git push`。
