@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
title Дашборд аномалий

rem --- проверяем, что .venv есть и создан правильным Python ---
set "VENV_OK=0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) and sys.maxsize>2**32 else 1)" >nul 2>nul
    if not errorlevel 1 set "VENV_OK=1"
)
if "%VENV_OK%"=="0" (
    echo Окружение отсутствует или создано неподходящим Python - запускаю install.bat ...
    call install.bat
)
if not exist ".venv\Scripts\python.exe" (
    echo ОШИБКА: окружение не создано. Запустите install.bat и прочитайте сообщение.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -c "import flask, pandas, numpy, onnxruntime, webview" >nul 2>nul
if errorlevel 1 (
    echo Доустанавливаю зависимости приложения...
    ".venv\Scripts\python.exe" -m pip install -r requirements-desktop.txt
    if errorlevel 1 (
        echo ОШИБКА установки. Запустите install.bat заново.
        pause
        exit /b 1
    )
)

echo.
echo Запуск приложения: откроется отдельное окно с дашбордом (не браузер).
echo Если оконный режим недоступен, откроется браузер http://127.0.0.1:5000
echo Для остановки закройте окно приложения или это окно консоли.
echo.
".venv\Scripts\python.exe" desktop_window.py %*
if errorlevel 1 (
    echo.
    echo Приложение завершилось с ошибкой. Журнал: %LOCALAPPDATA%\AnomalyDetector\app.log
)
pause
