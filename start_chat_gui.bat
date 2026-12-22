@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHON_EXE=.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo [info] .venv\Scripts\python.exe が見つからないため、システムの python を使用します。
    set "PYTHON_EXE=python"
)

echo [start_chat_gui] Using Python: %PYTHON_EXE%
"%PYTHON_EXE%" src\web_chat.py --open-browser %*
if errorlevel 1 (
    echo.
    echo [error] Web チャット GUI の起動に失敗しました。上のエラーメッセージを確認してください。
    pause
    exit /b 1
)
