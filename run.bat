@echo off
chcp 65001 >nul
cd /d "%~dp0"

if exist "venv\Scripts\python.exe" (
    set "PYTHON=venv\Scripts\python.exe"
) else (
    set "PYTHON=python"
)

if not exist "models\fashion_mnist_cnn.pth" (
    echo Модель не найдена. Сначала обучите её:
    echo     %PYTHON% train.py
    pause
    exit /b 1
)

echo Запуск FashionLens...
echo Откройте в браузере http://127.0.0.1:5000
echo Остановка: Ctrl+C
echo.
%PYTHON% app.py
pause
