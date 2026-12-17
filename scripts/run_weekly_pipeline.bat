@echo off
cd /d "%~dp0.."

if not exist "logs" mkdir "logs"
set "log_file=logs\weekly_pipeline.log"

for /f "delims=" %%I in ('powershell -NoProfile -Command "Get-Date -Format 'yyyy-MM-dd HH:mm:ss'"') do set "start_ts=%%I"
for /f "delims=" %%I in ('powershell -NoProfile -Command "[DateTimeOffset]::Now.ToUnixTimeSeconds()"') do set "start_epoch=%%I"

echo ========================================================
echo  TESS-Lakehouse: Weekly NASA ETL, BLS ^& AI Brief Pipeline
echo  Started: %start_ts%
echo ========================================================

:step_1
echo [1/4] Ingesting NASA Exoplanet Archive TAP tables...
".venv\Scripts\python.exe" -m src.ingest_nasa
if %errorlevel% neq 0 goto :error_1

:step_2
echo [2/4] Transforming ^& enriching Silver Parquet + Lifetime Tracker...
".venv\Scripts\python.exe" -m src.transform_parquet
if %errorlevel% neq 0 goto :error_2

:step_3
echo [3/4] Running multi-core BLS light-curve scanner on Habitable Zone TOIs...
".venv\Scripts\python.exe" -m src.lightcurve_scanner
if %errorlevel% neq 0 goto :error_3

:step_4
echo [4/4] Generating AI Habitable Zone vetting brief...
".venv\Scripts\python.exe" -m src.bedrock_analyst
if %errorlevel% neq 0 goto :error_4

for /f "delims=" %%I in ('powershell -NoProfile -Command "Get-Date -Format 'yyyy-MM-dd HH:mm:ss'"') do set "end_ts=%%I"
for /f "delims=" %%I in ('powershell -NoProfile -Command "$d=[TimeSpan]::FromSeconds([DateTimeOffset]::Now.ToUnixTimeSeconds() - %start_epoch%); '{0:hh\:mm\:ss}' -f $d"') do set "elapsed=%%I"

>> "%log_file%" echo [%end_ts%] STATUS=SUCCESS ^| Started=%start_ts% ^| Finished=%end_ts% ^| Elapsed=%elapsed%

echo.
echo ========================================================
echo  [SUCCESS] Weekly TESS-Lakehouse pipeline complete!
echo  Started:  %start_ts%
echo  Finished: %end_ts%
echo  Elapsed:  %elapsed%
echo  Logged:   %log_file%
echo ========================================================
if /i not "%~1"=="--nopause" pause
exit /b 0

:error_1
set "err=%errorlevel%"
set "failed_step=Step [1/4] ingest_nasa"
echo.
echo [ERROR] %failed_step% stopped due to an error (exit code %err%).
if /i "%~1"=="--nopause" goto :log_failure
choice /c RQ /n /m "Press [R] to retry Step [1/4], or [Q] to quit: "
if errorlevel 2 goto :log_failure
if errorlevel 1 (
    echo.
    echo [RETRY] Resuming from Step [1/4]...
    goto :step_1
)

:error_2
set "err=%errorlevel%"
set "failed_step=Step [2/4] transform_parquet"
echo.
echo [ERROR] %failed_step% stopped due to an error (exit code %err%).
if /i "%~1"=="--nopause" goto :log_failure
choice /c RQ /n /m "Press [R] to retry Step [2/4], or [Q] to quit: "
if errorlevel 2 goto :log_failure
if errorlevel 1 (
    echo.
    echo [RETRY] Resuming from Step [2/4]...
    goto :step_2
)

:error_3
set "err=%errorlevel%"
set "failed_step=Step [3/4] lightcurve_scanner"
echo.
echo [ERROR] %failed_step% stopped due to an error (exit code %err%).
if /i "%~1"=="--nopause" goto :log_failure
choice /c RQ /n /m "Press [R] to retry Step [3/4], or [Q] to quit: "
if errorlevel 2 goto :log_failure
if errorlevel 1 (
    echo.
    echo [RETRY] Resuming from Step [3/4]...
    goto :step_3
)

:error_4
set "err=%errorlevel%"
set "failed_step=Step [4/4] bedrock_analyst"
echo.
echo [ERROR] %failed_step% stopped due to an error (exit code %err%).
if /i "%~1"=="--nopause" goto :log_failure
choice /c RQ /n /m "Press [R] to retry Step [4/4], or [Q] to quit: "
if errorlevel 2 goto :log_failure
if errorlevel 1 (
    echo.
    echo [RETRY] Resuming from Step [4/4]...
    goto :step_4
)

:log_failure
for /f "delims=" %%I in ('powershell -NoProfile -Command "Get-Date -Format 'yyyy-MM-dd HH:mm:ss'"') do set "end_ts=%%I"
for /f "delims=" %%I in ('powershell -NoProfile -Command "$d=[TimeSpan]::FromSeconds([DateTimeOffset]::Now.ToUnixTimeSeconds() - %start_epoch%); '{0:hh\:mm\:ss}' -f $d"') do set "elapsed=%%I"
>> "%log_file%" echo [%end_ts%] STATUS=FAILED (%failed_step%, exit=%err%) ^| Started=%start_ts% ^| Finished=%end_ts% ^| Elapsed=%elapsed%
exit /b %err%
