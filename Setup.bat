@echo off
setlocal
pushd "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" goto setup
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 goto create
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" goto direct
echo Installing Python 3.12 using Windows Package Manager...
winget install --exact --id Python.Python.3.12 --source winget --scope user
if errorlevel 1 goto fail
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" goto direct

:create
py -3.12 -m venv ".venv"
if errorlevel 1 goto fail
goto setup

:direct
"%LocalAppData%\Programs\Python\Python312\python.exe" -m venv ".venv"
if errorlevel 1 goto fail

:setup
".venv\Scripts\python.exe" -m deploy.setup_windows %*
if errorlevel 1 goto fail
popd
exit /b 0

:fail
echo Setup could not finish. Review the message above, then run Setup.bat again.
if not defined CI pause
popd
exit /b 1
