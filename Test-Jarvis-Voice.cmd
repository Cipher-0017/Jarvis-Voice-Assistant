@echo off
rem Run the Jarvis voice self test and keep the window open with the results.
setlocal
cd /d "%~dp0"

if not defined OPENJARVIS_DIR set "OPENJARVIS_DIR=%LOCALAPPDATA%\OpenJarvis\src"
set "PYTHON=%OPENJARVIS_DIR%\.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
  echo Could not find %PYTHON%
  pause
  exit /b 1
)

echo Checking microphone, wake word, transcription, Jarvis API and speech...
echo.
"%PYTHON%" "%~dp0jarvis_voice.py" --test-mode
echo.
echo Detailed log: %~dp0voice.log
pause
