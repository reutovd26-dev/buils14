@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
title Установка дашборда аномалий

echo ============================================================
echo   Установка зависимостей приложения (без PyTorch)
echo ============================================================
echo.
echo [1/4] Ищу Python 3.10-3.13 (64-bit)...

set "PYCMD="
for %%V in (3.12 3.11 3.13 3.10) do call :find_py %%V
if not defined PYCMD (
    python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) and sys.maxsize>2**32 else 1)" >nul 2>nul
    if not errorlevel 1 set "PYCMD=python"
)
if not defined PYCMD goto :no_python

echo       Использую: %PYCMD%
%PYCMD% -c "import sys; print('      Версия:', sys.version.split()[0], '64-bit' if sys.maxsize>2**32 else '32-bit')"
echo.

echo [2/4] Проверяю виртуальное окружение .venv ...
set "VENV_OK=0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,13) and sys.maxsize>2**32 else 1)" >nul 2>nul
    if not errorlevel 1 set "VENV_OK=1"
)
if "%VENV_OK%"=="0" (
    if exist ".venv" (
        echo       Старое окружение создано не тем Python - удаляю и создаю заново...
        rmdir /s /q ".venv"
    ) else (
        echo       Создаю .venv ...
    )
    %PYCMD% -m venv .venv
    if errorlevel 1 goto :venv_fail
)
echo       OK
echo.

echo [3/4] Обновляю pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul 2>nul

echo [4/4] Устанавливаю numpy, pandas, flask, onnxruntime, pywebview (2-5 минут)...
".venv\Scripts\python.exe" -m pip install -r requirements-desktop.txt
if errorlevel 1 goto :pip_fail

echo.
echo ============================================================
echo   ГОТОВО! Запустите start.bat (двойной клик) - откроется
echo   окно приложения с дашбордом.
echo   Нужно обучение (run_all.py)? Запустите train_and_start.bat
echo ============================================================
pause
exit /b 0

:find_py
if defined PYCMD goto :eof
py -%~1 -c "import sys; sys.exit(0 if sys.maxsize>2**32 else 1)" >nul 2>nul
if not errorlevel 1 set "PYCMD=py -%~1"
goto :eof

:no_python
echo.
echo ОШИБКА: не найден подходящий Python (нужен 3.10-3.13, 64-bit).
echo Слишком новый Python (3.14/3.15) или 32-bit не подходит:
echo под него нет пакета onnxruntime, отсюда ошибка
echo "No matching distribution found for onnxruntime".
echo.
echo РЕШЕНИЕ: установите Python 3.12.10 (64-bit) отсюда:
echo https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe
echo При установке отметьте галочку "Add python.exe to PATH".
echo Старый Python удалять не нужно. После установки запустите этот файл снова.
echo.
pause
exit /b 1

:venv_fail
echo ОШИБКА: не удалось создать виртуальное окружение .venv
pause
exit /b 1

:pip_fail
echo.
echo ОШИБКА установки пакетов. Проверьте интернет и запустите install.bat снова.
pause
exit /b 1
