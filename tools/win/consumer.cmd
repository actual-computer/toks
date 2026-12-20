@echo off
rem tools/win/consumer.cmd <unpacked bundle>: the consumer check of toks-<v>-windows-x86_64.zip (docs/release.md), from
rem the source root: tools\win\consumer.c built against the bundle's include\ and lib\ alone, five ways, and each run on
rem tests\data\spm\llamalike.json:
rem   clang_static   clang, lib\libtoks.lib + lib\libtoks_img.lib
rem   clang_dll      clang, the import libraries lib\toks.lib + lib\toks_img.lib, the dlls copied beside the program
rem   cl_static      cl /MT (its default, the static C runtime), the static libraries
rem   cl_static_md   cl /MD (the C runtime's dll), the static libraries
rem   cl_dll         cl, the import libraries and the dlls
rem clang: %TOKS_LLVM_BIN%\clang.exe as tools\win\build.cmd; cl: the one on PATH, else vcvars64.bat of the newest
rem Visual Studio with the x64 tools (vswhere).
setlocal enabledelayedexpansion
if "%~1"=="" (echo usage: tools\win\consumer.cmd ^<unpacked bundle^> & exit /b 2)
set D=%~1
if not exist "%D%\include\toks.h" (echo consumer.cmd: no include\toks.h under %D% & exit /b 2)
if "%TOKS_LLVM_BIN%"=="" set TOKS_LLVM_BIN=%USERPROFILE%\.cache\toks-llvm\21.1.8\bin
set CC="%TOKS_LLVM_BIN%\clang.exe"
set T=build\consumer
set SRC=tools\win\consumer.c
set TOK=tests\data\spm\llamalike.json
set FAIL=0
if exist %T% rmdir /s /q %T%
for %%d in (clang_static clang_dll cl_static cl_static_md cl_dll) do mkdir %T%\%%d
for %%d in (clang_dll cl_dll) do copy /y "%D%\lib\*.dll" %T%\%%d >nul
set CCF=-std=c17 -Wall -Wextra -Werror -D_CRT_SECURE_NO_WARNINGS
%CC% %CCF% "-I%D%\include" -o %T%\clang_static\consumer.exe %SRC% "%D%\lib\libtoks.lib" "%D%\lib\libtoks_img.lib"
if errorlevel 1 (echo FAIL build clang_static & set FAIL=1)
%CC% %CCF% "-I%D%\include" -o %T%\clang_dll\consumer.exe %SRC% "%D%\lib\toks.lib" "%D%\lib\toks_img.lib"
if errorlevel 1 (echo FAIL build clang_dll & set FAIL=1)
where cl >nul 2>nul
if not errorlevel 1 goto havecl
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if not exist "%VS%\VC\Auxiliary\Build\vcvars64.bat" (echo FAIL no Visual Studio with the x64 tools & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
:havecl
set CLF=/nologo /std:c11 /W3 /WX /D_CRT_SECURE_NO_WARNINGS
cl %CLF% "/I%D%\include" /Fo%T%\cl_static\ /Fe%T%\cl_static\consumer.exe %SRC% "%D%\lib\libtoks.lib" "%D%\lib\libtoks_img.lib"
if errorlevel 1 (echo FAIL build cl_static & set FAIL=1)
cl %CLF% /MD "/I%D%\include" /Fo%T%\cl_static_md\ /Fe%T%\cl_static_md\consumer.exe %SRC% "%D%\lib\libtoks.lib" "%D%\lib\libtoks_img.lib"
if errorlevel 1 (echo FAIL build cl_static_md & set FAIL=1)
cl %CLF% "/I%D%\include" /Fo%T%\cl_dll\ /Fe%T%\cl_dll\consumer.exe %SRC% "%D%\lib\toks.lib" "%D%\lib\toks_img.lib"
if errorlevel 1 (echo FAIL build cl_dll & set FAIL=1)
for %%d in (clang_static clang_dll cl_static cl_static_md cl_dll) do (
  echo == %%d
  %T%\%%d\consumer.exe %TOK%
  if !errorlevel! neq 0 (echo -- FAIL %%d exit !errorlevel! & set FAIL=1)
)
echo consumer.cmd: FAIL=%FAIL%
exit /b %FAIL%
