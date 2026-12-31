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

rem Find a base Python 3.12 interpreter. The py launcher cannot always
rem select a uv-managed Python with a plain -3.12, so also read the base
rem location recorded in an existing venv's pyvenv.cfg, and ask uv itself.
set "BASE_HOME="
if exist "%ROOT%.venv\pyvenv.cfg" for /f "tokens=2* delims==" %%A in ('findstr /b /c:"home" "%ROOT%.venv\pyvenv.cfg"') do set "BASE_HOME=%%A"
if not defined BASE_HOME if exist "%ROOT%.venv-uv.bak\pyvenv.cfg" for /f "tokens=2* delims==" %%A in ('findstr /b /c:"home" "%ROOT%.venv-uv.bak\pyvenv.cfg"') do set "BASE_HOME=%%A"
if defined BASE_HOME if "%BASE_HOME:~0,1%"==" " set "BASE_HOME=%BASE_HOME:~1%"
set "BASE_EXE="
if defined BASE_HOME set "BASE_EXE=%BASE_HOME%\python.exe"
if not defined BASE_EXE for /f "delims=" %%A in ('uv python find 3.12 2^>nul') do set "BASE_EXE=%%A"

rem Windows application control (Device Guard / Smart App Control) can block
rem the unsigned launcher that uv places in .venv\Scripts\python.exe. A venv
rem created by the standard library (python -m venv) holds a plain copy of
rem the base interpreter instead, which the policy lets through. If an old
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
    py -3.12 -m venv "%ROOT%.venv" 2>nul
    if not exist "%PYTHON%" if defined BASE_EXE "%BASE_EXE%" -m venv "%ROOT%.venv"
    if not exist "%PYTHON%" (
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

rem A venv whose python.exe exists can still be missing packages when an
rem earlier install stopped halfway. Check that the app imports, and finish
rem the install instead of failing at launch with ModuleNotFoundError.
"%PYTHON%" -c "import gradio" >nul 2>nul
if errorlevel 1 (
    echo Dependencies are missing or incomplete. Installing...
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
