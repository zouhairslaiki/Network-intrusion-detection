@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import numpy, pandas, sklearn, seaborn, matplotlib, xgboost"
if errorlevel 1 goto failed
".venv\Scripts\python.exe" analyse.py
if errorlevel 1 goto failed
echo Analyse terminee. Les sorties sont dans resultats.
pause
exit /b 0

:failed
echo Echec. Consultez le message ci-dessus.
pause
exit /b 1
