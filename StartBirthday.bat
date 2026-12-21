@echo off
setlocal
rem Runs RubyBirthday.py with a real Python interpreter, never through the .py file association.
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo Python 3 was not found. Install it from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during setup, then run this file again.
    pause
    exit /b 1
)

%PY% -c "import numpy, PIL, pygame, moderngl" >nul 2>nul
if errorlevel 1 (
    echo Installing the required packages, this only happens once...
    %PY% -m pip install --upgrade -r "%~dp0requirements.txt"
    if errorlevel 1 (
        echo.
        echo Package installation failed. See the messages above.
        pause
        exit /b 1
    )
)

%PY% "%~dp0RubyBirthday.py" %*
if errorlevel 1 (
    echo.
    echo The animation stopped with an error. See the messages above.
    pause
)
endlocal
