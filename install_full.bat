@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
title Установка полного набора (обучение + приложение)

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

echo Устанавливаю полный набор: torch, scikit-learn, matplotlib, onnx ...
echo (torch ~200 МБ, установка может занять 5-15 минут, делается один раз)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo ОШИБКА установки. Проверьте интернет и повторите.
    pause
    exit /b 1
)
echo.
echo ГОТОВО. Полный цикл (генерация - обучение - отчёт - приложение):
echo запустите train_and_start.bat двойным кликом.
pause
