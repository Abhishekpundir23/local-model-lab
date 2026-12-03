@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if not errorlevel 1 (
    py -3 start.py %*
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo Install Python 3.9 or newer from https://www.python.org/downloads/windows/ and open Start Chat again.
    ) else (
        python start.py %*
    )
)
pause
