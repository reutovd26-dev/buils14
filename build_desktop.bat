@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
title Сборка десктоп-бандла (NF-08)

rem Автономный .exe без PyTorch: dist\AnomalyDetector\AnomalyDetector.exe
rem Требуется Python 3.10-3.13 и зависимости requirements-desktop.txt.

where python >nul 2>nul
if errorlevel 1 (
    echo ОШИБКА: Python не найден. Установите Python 3.10-3.13 x64.
    pause
    exit /b 1
)

python -m pip install --quiet -r requirements-desktop.txt pyinstaller>=6,^<7
if errorlevel 1 (
    echo ОШИБКА: не удалось установить зависимости.
    pause
    exit /b 1
)

python build_desktop.py --smoke
if errorlevel 1 (
    echo ОШИБКА: сборка не прошла контроль размера/смоук-теста.
    pause
    exit /b 1
)

echo.
echo Готово: dist\AnomalyDetector\AnomalyDetector.exe
echo Отчёт о размере: reports\bundle_size.json
pause
