@echo off
setlocal
set "ROOT=%~dp0"
set "APP_DIR=%ROOT%irodori"
cd /d "%ROOT%"

if not exist "%APP_DIR%\gradio_app.py" (
    echo Irodori project files were not found in "%APP_DIR%".
    pause
    exit /b 1
)

set "PYTHON=%APP_DIR%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" if exist "%ROOT%.venv\Scripts\python.exe" set "PYTHON=%ROOT%.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    where.exe py >nul 2>nul
    if errorlevel 1 (
        echo Python 3.12 was not found. Install it and try again.
        pause
        exit /b 1
    )
    py -3.12 -m venv "%APP_DIR%\.venv"
    if errorlevel 1 (
        echo Could not create the Python environment.
        pause
        exit /b 1
    )
    set "PYTHON=%APP_DIR%\.venv\Scripts\python.exe"
    "%PYTHON%" -m pip install -r "%ROOT%requirements.txt"
    if errorlevel 1 (
        echo Could not install Irodori dependencies.
        pause
        exit /b 1
    )
)

set "IRODORI_DISABLE_TRITON=1"
set "IRODORI_ATTENTION_BACKEND=sdpa"
set "IRODORI_SDPA_CUDNN=0"

start "" /b powershell.exe -NoProfile -WindowStyle Hidden -Command "$url='http://127.0.0.1:7860/'; for($i=0;$i -lt 180;$i++){try{$r=Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2;if($r.StatusCode -eq 200){Start-Process $url;exit 0}}catch{};Start-Sleep -Seconds 1}"

cd /d "%APP_DIR%"
echo Starting Irodori-TTS. Keep this window open while using it.
"%PYTHON%" "%APP_DIR%\gradio_app.py" --server-name 127.0.0.1 --server-port 7860 --model-precision fp32 --codec-precision fp32
if errorlevel 1 (
    echo Irodori-TTS stopped with an error.
    pause
)

endlocal
