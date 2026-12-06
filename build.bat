@echo off
rem Builds build\mm_scalar.exe (inner loops kept scalar) and build\mm_vec.exe (auto-vectorized)
rem with MSVC. Needs the Visual Studio C++ build tools AND a Windows SDK.
setlocal
cd /d "%~dp0"

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (echo vswhere.exe not found - install Visual Studio Build Tools & exit /b 1)
rem -all: also accept installs that vswhere reports as incomplete.
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -all -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (echo MSVC C++ build tools not found & exit /b 1)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

if not exist build mkdir build
cl /nologo /O2 /W3 /DNOVEC /Fobuild\mm_scalar.obj /Febuild\mm_scalar.exe src\mm.c || exit /b 1
cl /nologo /O2 /arch:AVX2 /W3 /Fobuild\mm_vec.obj /Febuild\mm_vec.exe src\mm.c || exit /b 1
echo Built build\mm_scalar.exe and build\mm_vec.exe
