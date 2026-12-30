@echo off
setlocal
title moemoe_maker
set "ROOT=%~dp0"
cd /d "%ROOT%"

if not exist "%ROOT%app\gradio_app.py" (
    echo moemoe_maker project files were not found in "%ROOT%".
    pause
    exit /b 1
)

set "PYTHON=%ROOT%.venv\Scripts\python.exe"

rem Windows application control (Device Guard / Smart App Control) can block
rem the unsigned launcher that uv places in .venv\Scripts\python.exe. A venv
rem created by the standard library (py -m venv) holds a plain copy of the
rem base interpreter instead, which the policy lets through. If an old
rem uv-created venv is found, set it aside and rebuild it the standard way.
if exist "%ROOT%.venv\pyvenv.cfg" (
    findstr /c:"uv =" "%ROOT%.venv\pyvenv.cfg" >nul 2>nul
    if not errorlevel 1 (
        echo Found a uv-created virtual environment. Moving it to .venv-uv.bak and rebuilding...
        if exist "%ROOT%.venv-uv.bak" rmdir /s /q "%ROOT%.venv-uv.bak"
        move "%ROOT%.venv" "%ROOT%.venv-uv.bak" >nul
    )
)

if not exist "%PYTHON%" (
    where.exe py >nul 2>nul
    if errorlevel 1 (
        echo Python launcher was not found. Install Python 3.12 and try again.
        pause
        exit /b 1
    )
    py -3.12 -m venv "%ROOT%.venv"
    if errorlevel 1 (
        echo Could not create the Python environment. Python 3.12 is required.
        pause
        exit /b 1
    )
    "%PYTHON%" -m pip install -r "%ROOT%requirements.txt"
    if errorlevel 1 (
        echo Could not install moemoe_maker dependencies.
        pause
        exit /b 1
    )
)

set "PYTHONPATH=%ROOT%core;%ROOT%app;%PYTHONPATH%"
set "IRODORI_DISABLE_TRITON=1"
set "IRODORI_ATTENTION_BACKEND=sdpa"
set "IRODORI_SDPA_CUDNN=0"

start "" /b powershell.exe -NoProfile -WindowStyle Hidden -Command "$url='http://127.0.0.1:7860/'; for($i=0;$i -lt 180;$i++){try{$r=Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2;if($r.StatusCode -eq 200){Start-Process $url;exit 0}}catch{};Start-Sleep -Seconds 1}"

echo Starting moemoe_maker. Keep this window open while using it.
"%PYTHON%" "%ROOT%app\gradio_app.py" --server-name 127.0.0.1 --server-port 7860 --model-precision fp32 --codec-precision fp32
if errorlevel 1 (
    echo moemoe_maker stopped with an error.
    pause
)

endlocal
