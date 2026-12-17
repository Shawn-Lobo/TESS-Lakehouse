@echo off
cd /d "%~dp0.."

if not exist "logs" mkdir "logs"
set "log_file=logs\daily_sweep.log"

for /f "delims=" %%I in ('powershell -NoProfile -Command "Get-Date -Format 'yyyy-MM-dd HH:mm:ss'"') do set "start_ts=%%I"
for /f "delims=" %%I in ('powershell -NoProfile -Command "[DateTimeOffset]::Now.ToUnixTimeSeconds()"') do set "start_epoch=%%I"

set /a batch=0
set /a total_stars=0

:loop
set /a batch+=1
echo ========================================================
echo  TESS-Lakehouse: Daily CTOI Discovery ^& Vetting Sweep [Batch #%batch%]
echo ========================================================

:run_discovery
".venv\Scripts\python.exe" -m src.ctoi_discovery --limit 100
if %errorlevel% neq 0 goto :error_discovery

:run_vetter
".venv\Scripts\python.exe" -m src.ctoi_vetter
if %errorlevel% neq 0 goto :error_vetter

set /a total_stars+=100
echo.
echo [SUCCESS] Batch #%batch% complete! (Session total: %total_stars% stars scanned)

if /i "%~1"=="--nopause" goto :log_success

echo.
choice /c YN /n /m "Run another batch of 100 stars? [Y/N]: "
if errorlevel 2 goto :log_success
if errorlevel 1 (
    echo.
    goto :loop
)

:log_success
for /f "delims=" %%I in ('powershell -NoProfile -Command "Get-Date -Format 'yyyy-MM-dd HH:mm:ss'"') do set "end_ts=%%I"
for /f "delims=" %%I in ('powershell -NoProfile -Command "$d=[TimeSpan]::FromSeconds([DateTimeOffset]::Now.ToUnixTimeSeconds() - %start_epoch%); '{0:hh\:mm\:ss}' -f $d"') do set "elapsed=%%I"
>> "%log_file%" echo [%end_ts%] STATUS=SUCCESS ^| Batches=%batch% ^| Stars=%total_stars% ^| Started=%start_ts% ^| Finished=%end_ts% ^| Elapsed=%elapsed%
echo Logged session summary to %log_file%.
exit /b 0

:error_discovery
set "err=%errorlevel%"
set "failed_step=Batch #%batch% ctoi_discovery"
echo.
echo [ERROR] %failed_step% stopped due to an error (exit code %err%).
if /i "%~1"=="--nopause" goto :log_failure
choice /c RQ /n /m "Press [R] to retry discovery, or [Q] to quit: "
if errorlevel 2 goto :log_failure
if errorlevel 1 (
    echo.
    echo [RETRY] Retrying ctoi_discovery for Batch #%batch%...
    goto :run_discovery
)

:error_vetter
set "err=%errorlevel%"
set "failed_step=Batch #%batch% ctoi_vetter"
echo.
echo [ERROR] %failed_step% stopped due to an error (exit code %err%).
if /i "%~1"=="--nopause" goto :log_failure
choice /c RQ /n /m "Press [R] to retry vetting only, or [Q] to quit: "
if errorlevel 2 goto :log_failure
if errorlevel 1 (
    echo.
    echo [RETRY] Resuming ctoi_vetter for Batch #%batch%...
    goto :run_vetter
)

:log_failure
for /f "delims=" %%I in ('powershell -NoProfile -Command "Get-Date -Format 'yyyy-MM-dd HH:mm:ss'"') do set "end_ts=%%I"
for /f "delims=" %%I in ('powershell -NoProfile -Command "$d=[TimeSpan]::FromSeconds([DateTimeOffset]::Now.ToUnixTimeSeconds() - %start_epoch%); '{0:hh\:mm\:ss}' -f $d"') do set "elapsed=%%I"
>> "%log_file%" echo [%end_ts%] STATUS=FAILED (%failed_step%, exit=%err%) ^| CompletedStars=%total_stars% ^| Started=%start_ts% ^| Finished=%end_ts% ^| Elapsed=%elapsed%
exit /b %err%
