@echo off
setlocal

REM ------------------------------------------------------------
REM RetinoGuard Project Launcher
REM Starts:
REM 1) FastAPI backend on http://0.0.0.0:8000
REM 2) Lovable frontend on http://0.0.0.0:5174
REM ------------------------------------------------------------

set "ROOT=%~dp0"
set "BACKEND_PY=%ROOT%.venv\Scripts\python.exe"
set "FRONTEND_DIR=%ROOT%frontend\clarity-vision-assistant"
set "LAN_IP="

if not exist "%BACKEND_PY%" (
  echo [ERROR] Backend Python not found at:
  echo         %BACKEND_PY%
  echo.
  echo Make sure your virtual environment exists in .venv
  pause
  exit /b 1
)

if not exist "%FRONTEND_DIR%\package.json" (
  echo [ERROR] Frontend folder not found:
  echo         %FRONTEND_DIR%
  echo.
  pause
  exit /b 1
)

where npm >nul 2>nul
if errorlevel 1 (
  echo [ERROR] npm was not found in PATH.
  echo Install Node.js, then try again.
  pause
  exit /b 1
)

echo Starting backend and frontend...
echo.

call :kill_port 8000
call :kill_port 5174

start "RetinoGuard Backend (FastAPI)" "%ComSpec%" /d /k "cd /d "%ROOT%" && "%BACKEND_PY%" -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000"
start "RetinoGuard Frontend (Lovable)" "%ComSpec%" /d /k "cd /d "%FRONTEND_DIR%" && call npm run dev -- --host 0.0.0.0 --port 5174"

for /f "tokens=2 delims=:" %%A in ('ipconfig ^| findstr /C:"IPv4 Address"') do (
  set "LAN_IP=%%A"
  goto :ip_found
)

:ip_found
if defined LAN_IP (
  set "LAN_IP=%LAN_IP: =%"
  echo Backend:  http://%LAN_IP%:8000
  echo Frontend: http://%LAN_IP%:5174
) else (
  echo Backend:  http://YOUR_PC_IP:8000
  echo Frontend: http://YOUR_PC_IP:5174
)
echo.
echo If phone cannot connect, allow Node.js and Python in Windows Firewall.
echo.
echo Both services were launched in separate terminal windows.
echo Close those windows to stop the project.

endlocal
exit /b 0

:kill_port
set "TARGET_PORT=%~1"
for /f "tokens=5" %%I in ('netstat -ano ^| findstr /R /C:":%TARGET_PORT% .*LISTENING"') do (
  echo [INFO] Port %TARGET_PORT% in use by PID %%I. Stopping old process...
  taskkill /PID %%I /F >nul 2>nul
)
exit /b 0
