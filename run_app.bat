@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Khong tim thay .venv\Scripts\python.exe
  echo Hay tao va cai dependencies truoc.
  pause
  exit /b 1
)

echo Dang chay web app local...
".venv\Scripts\python.exe" app.py

pause
