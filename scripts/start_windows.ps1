[CmdletBinding()]
param(
    [int]$Port = 8501,
    [switch]$NoBrowser,
    [switch]$ForceInstall
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location -LiteralPath $RepoRoot

$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$ReqFile = Join-Path $RepoRoot "requirements.txt"
$HashFile = Join-Path $VenvDir ".requirements.sha256"

function Resolve-PythonBootstrap {
    if (Get-Command "py" -ErrorAction SilentlyContinue) {
        $pyOk = & py -3.11 -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $pyOk) {
            return @{ Exe = "py"; Args = @("-3.11") }
        }
    }
    foreach ($cmd in @("python", "python3")) {
        if (Get-Command $cmd -ErrorAction SilentlyContinue) {
            $verOk = & $cmd -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" 2>$null
            if ($LASTEXITCODE -eq 0) {
                return @{ Exe = $cmd; Args = @() }
            }
        }
    }
    throw "未找到 Python >= 3.11。请先安装 Python 3.11+（https://www.python.org/downloads/），并勾选 Add to PATH。"
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Greenhouse Energy Lens - 开源净室演示平台" -ForegroundColor Cyan
Write-Host "  数据声明：内置数据 100% 代码合成，非真实温室实测。" -ForegroundColor Yellow
Write-Host "============================================================" -ForegroundColor Cyan

if (-not (Test-Path -LiteralPath $VenvPython)) {
    $boot = Resolve-PythonBootstrap
    Write-Host "[1/3] 创建独立虚拟环境 .venv ..."
    & $boot.Exe @($boot.Args + @("-m", "venv", ".venv"))
    if ($LASTEXITCODE -ne 0) { throw "虚拟环境创建失败。" }
} else {
    Write-Host "[1/3] 复用已有虚拟环境 .venv"
}

$reqHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $ReqFile).Hash
$savedHash = if (Test-Path -LiteralPath $HashFile) {
    (Get-Content -LiteralPath $HashFile -Raw).Trim().TrimStart([char]0xFEFF)
} else { "" }

if ($ForceInstall -or ($reqHash -ne $savedHash)) {
    Write-Host "[2/3] 安装/同步依赖（requirements.txt 哈希变化）..."
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -r $ReqFile
    if ($LASTEXITCODE -ne 0) { throw "依赖安装失败，请检查网络或代理设置。" }
    [System.IO.File]::WriteAllText($HashFile, $reqHash, [System.Text.UTF8Encoding]::new($false))
} else {
    Write-Host "[2/3] 依赖哈希未变化，跳过重复安装"
}

$headlessValue = if ($NoBrowser) { "true" } else { "false" }
Write-Host "[3/3] 启动 Streamlit 服务：http://localhost:$Port" -ForegroundColor Green
Write-Host "按 Ctrl+C 可停止服务。"
& $VenvPython -m streamlit run app.py --server.port=$Port --server.headless=$headlessValue
