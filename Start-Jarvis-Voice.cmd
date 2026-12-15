@echo off
rem Start the hands-free Jarvis voice assistant (no Windows startup entry).
setlocal
cd /d "%~dp0"

if not defined OPENJARVIS_DIR set "OPENJARVIS_DIR=%LOCALAPPDATA%\OpenJarvis\src"
set "PYTHONW=%OPENJARVIS_DIR%\.venv\Scripts\pythonw.exe"
set "SCRIPT=%~dp0jarvis_voice.py"
set "PIDFILE=%~dp0voice.pid"

if not exist "%PYTHONW%" (
  echo Could not find %PYTHONW%
  pause
  exit /b 1
)

if exist "%PIDFILE%" (
  set /p OLDPID=<"%PIDFILE%"
  tasklist /FI "PID eq %OLDPID%" 2>nul | find "%OLDPID%" >nul
  if not errorlevel 1 (
    echo Jarvis voice is already running with PID %OLDPID%.
    exit /b 0
  )
  del "%PIDFILE%" >nul 2>&1
)

echo Starting Jarvis voice...
start "" "%PYTHONW%" "%SCRIPT%"
echo Started. Log: %~dp0voice.log
