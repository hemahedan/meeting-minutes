@echo off
REM 一键启动脚本（Windows）。首次运行会创建虚拟环境并安装依赖。
setlocal

if not exist ".venv" (
    echo [1/2] 创建虚拟环境并安装依赖...
    python -m venv .venv
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip
    pip install -r requirements.txt
) else (
    call .venv\Scripts\activate.bat
)

echo [2/2] 启动应用...
streamlit run app.py

endlocal
