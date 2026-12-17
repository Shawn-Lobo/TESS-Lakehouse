@echo off
cd /d "%~dp0.."
echo ========================================================
echo  TESS-Lakehouse: Weekly NASA ETL, BLS & AI Brief Pipeline
echo ========================================================

echo [1/4] Ingesting NASA Exoplanet Archive TAP tables...
".venv\Scripts\python.exe" -m src.ingest_nasa
if %errorlevel% neq 0 goto :error

echo [2/4] Transforming & enriching Silver Parquet + Lifetime Tracker...
".venv\Scripts\python.exe" -m src.transform_parquet
if %errorlevel% neq 0 goto :error

echo [3/4] Running multi-core BLS light-curve scanner on Habitable Zone TOIs...
".venv\Scripts\python.exe" -m src.lightcurve_scanner
if %errorlevel% neq 0 goto :error

echo [4/4] Generating AI Habitable Zone vetting brief...
".venv\Scripts\python.exe" -m src.bedrock_analyst
if %errorlevel% neq 0 goto :error

echo.
echo [SUCCESS] Weekly TESS-Lakehouse pipeline complete!
if /i not "%~1"=="--nopause" pause
exit /b 0

:error
echo.
echo [ERROR] Pipeline stopped due to an error (exit code %errorlevel%).
if /i not "%~1"=="--nopause" pause
exit /b %errorlevel%
