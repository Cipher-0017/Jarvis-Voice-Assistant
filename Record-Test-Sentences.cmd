@echo off
rem Record 20 generic voice command clips (10 normal + 10 quiet/far) for non-interactive STT benchmarking.
setlocal
cd /d "%~dp0"

if not defined OPENJARVIS_DIR set "OPENJARVIS_DIR=%LOCALAPPDATA%\OpenJarvis\src"
set "PYTHON=%OPENJARVIS_DIR%\.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
  echo Could not find %PYTHON%
  pause
  exit /b 1
)

echo Launching Jarvis 20-sentence resumable recorder (no key presses needed)...
echo.
"%PYTHON%" "%~dp0record_stt_samples.py" %*
echo.
pause
