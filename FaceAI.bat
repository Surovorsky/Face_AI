@echo off
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 goto usepy
where python >nul 2>nul
if %errorlevel%==0 goto usepython
echo Python 3.9 or newer was not found.
echo Install it from https://www.python.org/downloads/ and tick Add python.exe to PATH.
echo Python ne najden. Ustanovite ego s python.org i postavte galochku Add python.exe to PATH.
pause
exit /b 1
:usepy
py -3 launcher.py
goto done
:usepython
python launcher.py
:done
if errorlevel 1 pause
