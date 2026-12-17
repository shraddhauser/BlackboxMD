@echo off
rem BlackboxMD multimodal - set up (first run only) and start the app at http://127.0.0.1:8000
rem Usage:  run.bat           start (builds the web app the first time)
rem         run.bat rebuild   rebuild the web app first (after changing frontend\src)
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo [setup] Creating the Python environment .venv ...
  python -m venv .venv || goto fail
  ".venv\Scripts\python" -m pip install -r requirements.txt || goto fail
)
if not exist "models\ct\weights\densenet121_v2.pth" (
  echo [setup] Downloading the CT model weights - checked by SHA-256 ...
  ".venv\Scripts\python" models\ct\infer.py --download-weights || echo [warn] CT weights not downloaded: CT studies will show as not analysed.
)
set NEED=
if not exist "models\xray\outputs\best_model.pth" set NEED=1
if not exist "models\mri\outputs\best_model.pth" set NEED=1
if not exist "models\ct\weights\densenet121_v3.pth" set NEED=1
if defined NEED (
  echo [setup] Downloading the X-ray, MRI and CT v3 weights - checked by SHA-256 ...
  ".venv\Scripts\python" scripts\download_weights.py || echo [warn] Some weights were not downloaded: those studies will show as not analysed.
)

if /i "%~1"=="rebuild" goto build
if not exist "frontend\dist\index.html" goto build
goto start
:build
where npm >nul 2>nul || (echo [error] Node.js is needed to build the web app: https://nodejs.org & goto fail)
pushd frontend
if not exist node_modules (
  call npm ci || (popd & goto fail)
)
call npm run build || (popd & goto fail)
popd

:start
echo.
echo BlackboxMD is starting at http://127.0.0.1:8000   (press Ctrl+C to stop)
echo Decision support only, not a diagnosis. Do not upload real patient data.
if not defined BLACKBOXMD_NO_BROWSER start "" cmd /c "timeout /t 5 >nul & start http://127.0.0.1:8000"
".venv\Scripts\python" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
goto :eof

:fail
echo.
echo Setup failed - see the messages above.
exit /b 1
