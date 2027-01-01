@echo off
REM build-win.bat: build q4e.exe on Windows (12 Dec 2026). Based on engine-q4e/build.sh.
REM
REM   engine-q4e\build-win.bat                       REM nvcc from PATH, MSVC as host compiler
REM   set "CUDA=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9" && engine-q4e\build-win.bat
REM
REM Requires: CUDA 12.x (12.9 recommended: last toolkit that can compile sm_60), Visual Studio 2019 or 2022
REM with the "Desktop development with C++" workload (cl.exe must be on PATH via vcvars64.bat or a VS Developer
REM Command Prompt), and a shell with the MSVC x64 environment set up.
REM
REM Output: engine-q4e\build\q4e.exe. The q4e.cu compile takes 6-10 minutes and needs ~3 GB of RAM.
setlocal EnableDelayedExpansion

set "HERE=%~dp0"
set "ROOT=%HERE%.."
set "B=%HERE%build"

where nvcc >nul 2>&1
if errorlevel 1 echo q4e build: no nvcc on PATH. Open a x64 Native Tools Command Prompt for VS with CUDA in PATH, or set CUDA.
if errorlevel 1 exit /b 1
if defined CUDA set "PATH=%CUDA%\bin;%PATH%"

where cl >nul 2>&1
if errorlevel 1 echo q4e build: no cl.exe. Run vcvars64.bat first, or use a x64 Native Tools Command Prompt for VS.
if errorlevel 1 exit /b 1

for /f "tokens=3" %%v in ('nvcc --version ^| findstr "release"') do set "CUDA_VER=%%v"
echo q4e build: nvcc CUDA %CUDA_VER%

if not exist "%B%" mkdir "%B%"

REM -arch=sm_60 is mandatory (Tesla P100). -diag-suppress 177 silences a harmless CUDA warning.
REM MSVC is the host compiler (nvcc picks cl.exe from PATH). C++17 matches build.sh.
set "NVFLAGS=-O3 -std=c++17 -arch=sm_60 -diag-suppress 177"

echo q4e build: compiling src\gguf_min.cpp and src\q4e_serve.cpp
nvcc %NVFLAGS% -c -o "%B%\gguf_min.obj" "%HERE%src\gguf_min.cpp"
if errorlevel 1 exit /b 1
nvcc %NVFLAGS% -c -o "%B%\q4e_serve.obj" "%HERE%src\q4e_serve.cpp"
if errorlevel 1 exit /b 1

echo q4e build: compiling src\q4e_d2.cu (DFlash 2 drafter, P100 sm_60 build)
nvcc %NVFLAGS% -c -o "%B%\q4e_d2.obj" "%HERE%src\q4e_d2.cu"
if errorlevel 1 exit /b 1

echo q4e build: compiling src\q4e_leap.cu, src\q4e_long.cu, src\q4e_head.cu (404 Engine kernels, 30 Dec)
nvcc %NVFLAGS% -c -o "%B%\q4e_leap.obj" "%HERE%src\q4e_leap.cu"
if errorlevel 1 exit /b 1
nvcc %NVFLAGS% -c -o "%B%\q4e_long.obj" "%HERE%src\q4e_long.cu"
if errorlevel 1 exit /b 1
nvcc %NVFLAGS% -c -o "%B%\q4e_head.obj" "%HERE%src\q4e_head.cu"
if errorlevel 1 exit /b 1

echo q4e build: compiling src\q4e_vit.cu (picture encoder, 31 Dec)
nvcc %NVFLAGS% -c -o "%B%\q4e_vit.obj" "%HERE%src\q4e_vit.cu"
if errorlevel 1 exit /b 1

echo q4e build: compiling src\q4e_vis.cpp (picture decoder/prep, beside q4e.exe)
cl /nologo /O2 /std:c++17 /EHsc /D_CRT_SECURE_NO_WARNINGS /I "%HERE%third_party" /Fo"%B%\q4e_vis.obj" /Fe"%B%\q4e_vis.exe" "%HERE%src\q4e_vis.cpp"
if errorlevel 1 exit /b 1

REM Windows sassfix driver is opt-in (Q4E_SASSFIX=1): +2.5 % reading. build-win-sassfix.py replays
REM nvcc's dryrun steps as argv lists with no shell involved; default is the plain nvcc build.
if not "%Q4E_SASSFIX%"=="1" goto plain_q4e
where python >nul 2>&1
if errorlevel 1 goto plain_q4e
echo q4e build: compiling src\q4e.cu with sassfix register pass (12-20 minutes the first time)
python "%HERE%\build-win-sassfix.py"
if errorlevel 1 exit /b 1
goto after_q4e
:plain_q4e
echo q4e build: compiling src\q4e.cu (6-10 minutes, ~3 GB RAM)
nvcc %NVFLAGS% -c -o "%B%\q4e.obj" "%HERE%src\q4e.cu"
if errorlevel 1 exit /b 1
:after_q4e

echo q4e build: linking
nvcc %NVFLAGS% -o "%B%\q4e.exe" "%B%\q4e.obj" "%B%\gguf_min.obj" "%B%\q4e_serve.obj" "%B%\q4e_d2.obj" "%B%\q4e_leap.obj" "%B%\q4e_long.obj" "%B%\q4e_head.obj" "%B%\q4e_vit.obj"
if errorlevel 1 exit /b 1

echo q4e build: done: %B%\q4e.exe and %B%\q4e_vis.exe
echo q4e build: next, see docs\WINDOWS.md for setup (model, tokenizer, profile) and run.
endlocal
