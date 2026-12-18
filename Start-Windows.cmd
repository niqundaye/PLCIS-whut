@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto deps
where py >nul 2>nul
if errorlevel 1 (
  python -m venv .venv
) else (
  py -3 -m venv .venv
)
if errorlevel 1 goto fail
:deps
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto fail
"%PY%" -m unittest tests test_extensions -v
if errorlevel 1 goto fail
set "OUT=results\local_%RANDOM%_%RANDOM%"
"%PY%" study.py --out "%OUT%"
if errorlevel 1 goto fail
"%PY%" rq2.py --out "%OUT%\privacy"
if errorlevel 1 goto fail
"%PY%" -m hardware.measure > "%OUT%\host.json"
if errorlevel 1 goto fail
echo Completed quick experiment. Outputs: %OUT%
start "" "%CD%\%OUT%"
pause
exit /b 0
:fail
echo Run failed. Check Python 3.12, internet access and the error above.
pause
exit /b 1
