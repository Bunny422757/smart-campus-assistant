@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" goto setup
if not exist ".sca-local\ready" goto setup
".venv\Scripts\python.exe" -m backend.local_app %*
if errorlevel 1 goto fail
popd
exit /b 0

:setup
echo Run Setup.bat first.
:fail
if not defined CI pause
popd
exit /b 1
