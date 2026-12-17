@echo off
cd /d "%~dp0.."
echo ========================================================
echo  TESS-Lakehouse: Daily CTOI Discovery & Vetting Sweep
echo ========================================================
".venv\Scripts\python.exe" -m src.ctoi_discovery --limit 100
if %errorlevel% neq 0 goto :error

".venv\Scripts\python.exe" -m src.ctoi_vetter
if %errorlevel% neq 0 goto :error

echo.
echo [SUCCESS] Daily CTOI sweep and vetting complete!
if /i not "%~1"=="--nopause" pause
exit /b 0

:error
echo.
echo [ERROR] Pipeline stopped due to an error (exit code %errorlevel%).
if /i not "%~1"=="--nopause" pause
exit /b %errorlevel%
