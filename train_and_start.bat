@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
title Полный цикл: обучение + приложение

set "VENV_OK=0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) and sys.maxsize>2**32 else 1)" >nul 2>nul
    if not errorlevel 1 set "VENV_OK=1"
)
if "%VENV_OK%"=="0" call install.bat
if not exist ".venv\Scripts\python.exe" (
    echo ОШИБКА: окружение не создано. Запустите install.bat и прочитайте сообщение.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -c "import torch, sklearn, matplotlib, onnx" >nul 2>nul
if errorlevel 1 (
    echo Доустанавливаю пакеты обучения: torch, scikit-learn, matplotlib, onnx
    echo (torch ~200 МБ, 5-15 минут, один раз)
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo ОШИБКА установки. Проверьте интернет и повторите.
        pause
        exit /b 1
    )
)

echo.
echo === Полный цикл: генерация - обучение - обнаружение - отчёт (1-3 минуты) ===
".venv\Scripts\python.exe" run_all.py %*
if errorlevel 1 (
    echo.
    echo Полный цикл завершился с ошибкой. Смотрите текст выше.
    pause
    exit /b 1
)
echo.
echo === Открываю приложение с новыми результатами ===
".venv\Scripts\python.exe" desktop_window.py
pause
