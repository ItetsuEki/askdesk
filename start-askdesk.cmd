@echo off
setlocal
pushd "%~dp0" || exit /b 1

python -c "import sys; raise SystemExit(sys.version_info < (3, 12))" >nul 2>&1
if not errorlevel 1 goto run_python

py -3 -c "import sys; raise SystemExit(sys.version_info < (3, 12))" >nul 2>&1
if not errorlevel 1 goto run_py

echo AskDesk needs Python 3.12 or later. Install it and try again.
set "result=1"
goto failed

:run_python
python -m src.run_local %*
set "result=%ERRORLEVEL%"
goto done

:run_py
py -3 -m src.run_local %*
set "result=%ERRORLEVEL%"

:done
if "%result%"=="0" goto end
echo.
echo AskDesk could not start. Check the message above.

:failed
pause

:end
popd
exit /b %result%
