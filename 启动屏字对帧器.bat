@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到虚拟环境 .venv\Scripts\python.exe
    echo 请先创建虚拟环境并安装依赖：python -m venv .venv ^&^& .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

set "PYTHONPATH=%~dp0src"
".venv\Scripts\python.exe" "%~dp0src\main.py" %*

if errorlevel 1 (
    echo.
    echo [错误] 程序异常退出，退出码：%errorlevel%
    pause
    exit /b %errorlevel%
)
