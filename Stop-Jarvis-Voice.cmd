@echo off
rem Stop the hands-free Jarvis voice assistant.
setlocal
set "PIDFILE=%~dp0voice.pid"

if not exist "%PIDFILE%" (
  echo Jarvis voice is not running.
  exit /b 0
)

set /p PID=<"%PIDFILE%"
if "%PID%"=="" (
  del "%PIDFILE%" >nul 2>&1
  echo Jarvis voice is not running.
  exit /b 0
)

echo Stopping Jarvis voice tree (PID %PID%)...
taskkill /PID %PID% /T /F >nul 2>&1
del "%PIDFILE%" >nul 2>&1
if errorlevel 1 (
  echo It may have already stopped.
) else (
  echo Stopped.
)
