@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || goto path_error
set "APP=%CD%\manga-remake-ui.exe"
if exist "%APP%" goto launch
set "APP=%CD%\target\release\manga-remake-ui.exe"
if exist "%APP%" goto launch
set "APP=%CD%\dist\manga-remake-ui\manga-remake-ui.exe"
if exist "%APP%" goto launch
rem Unified launcher: only check release folder or dist\manga-remake-ui.
if exist "%APP%" goto launch
echo Cannot find manga-remake-ui.exe in the release folder.
popd
pause
exit /b 2
:launch
if /i "%~1"=="--check-models" goto check_models
start "" "%APP%"
set "RC=%ERRORLEVEL%"
popd
if "%RC%"=="0" exit /b 0
echo Unable to start manga-remake-ui.exe. Error %RC%.
pause
exit /b %RC%
:path_error
echo Cannot access the application directory.
pause
exit /b 1

:check_models
if /i "%~2"=="--directml" (
    "%APP%" --check-models --directml
) else (
    "%APP%" --check-models
)
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
