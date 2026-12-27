@echo off
setlocal
title Greenhouse Energy Lens
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start_windows.ps1" %*
if errorlevel 1 (
  echo.
  echo 启动未完成，请查看上方报错信息。
  pause
  exit /b 1
)
endlocal
