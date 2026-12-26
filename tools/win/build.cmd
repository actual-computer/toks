@echo off
rem tools/win/build.cmd: the Makefile's lib + test rules on windows x86-64 (no make there), from the source root.
rem   tools\win\build.cmd          -> build\windows-x86_64\{libtoks.lib, toks.dll + toks.lib, tests\*.exe} and
rem                                   libtoks_img (src\img): {libtoks_img.lib, toks_img.dll + toks_img.lib}
rem   tools\win\build.cmd lib      -> the two static libraries alone (what python\setup.py links into the wheel)
rem %TOKS_WIN_BUILD%: the output directory instead of build\windows-x86_64 (the wheel's: build\python\win_amd64).
rem Compiler: %TOKS_LLVM_BIN%\clang.exe, default %USERPROFILE%\.cache\toks-llvm\21.1.8\bin (docs/machines.md, aimax395).
rem Same flags as the Makefile (OS=windows): CSTRICT for the library, CTEST for the tests, and its kernel rule:
rem every src\asm\x86_64\k*.S defines TOKS_HAVE_<NAME>=1 (the name upper-cased) for the library and the tests,
rem so the dispatch runs what is assembled, and the tests get TOKS_ASM_SOURCES (test_tier checks the wiring).
rem Also builds test_e2e against toks.dll, and per K3 asm tier present in src\asm\x86_64: test_k3 and
rem tests/k3/check.c with -DK3_SCAN=<tier>, both directly and through the abi canary harness (tests/k3/abi_k3.c).
rem And libtoks_chat (src\chat, the Makefile's CHAT_LIB: toks_chat.lib) with its test, tests\chat\test_chat.c.
setlocal enabledelayedexpansion
if "%TOKS_LLVM_BIN%"=="" set TOKS_LLVM_BIN=%USERPROFILE%\.cache\toks-llvm\21.1.8\bin
set CC="%TOKS_LLVM_BIN%\clang.exe"
set B=build\windows-x86_64
if not "%TOKS_WIN_BUILD%"=="" set B=%TOKS_WIN_BUILD%
set MODE=%1
set CSTRICT=-std=c17 -O3 -fno-strict-aliasing -fwrapv -Wall -Wextra -Wconversion -Wsign-conversion -Werror -fno-builtin-strlen -fno-builtin-bcmp
set CTEST=-std=c17 -O2 -fno-strict-aliasing -fwrapv -Wall -Wextra -Werror
set CPP=-Iinclude -Isrc\core -Isrc\platform -D_CRT_SECURE_NO_WARNINGS
rem libtoks_img: its own flags and objects (the Makefile's IMG_CSTRICT / IMG_CPPFLAGS), nothing shared with libtoks
set IMGC=-std=c17 -O3 -fno-strict-aliasing -fwrapv -Wall -Wextra -Wconversion -Wsign-conversion -Werror
set IMGCPP=-Iinclude -Isrc\img -I%B%\img_gen -D_CRT_SECURE_NO_WARNINGS
for %%d in (obj shobj tests img_gen img_obj img_shobj) do if not exist %B%\%%d mkdir %B%\%%d
set HAVE=
set ASMS=
for %%f in (src\asm\x86_64\*.S) do (
  set "ASMS=!ASMS! %%~nxf"
  set "N=%%~nf"
  if /i "!N:~0,1!"=="k" (
    for %%u in (A B C D E F G H I J K L M N O P Q R S T U V W X Y Z) do set "N=!N:%%u=%%u!"
    set "HAVE=!HAVE! -DTOKS_HAVE_!N!=1"
  )
)
if defined ASMS set "ASMS=!ASMS:~1!"
echo kernels: !HAVE!
rem have.txt: the Makefile's HAVE_FILE (the kernels built; tools/release.sh's MANIFEST reads it)
echo !HAVE! !ASMS!> %B%\have.txt
set FAIL=0
set OBJS=
set SHOBJS=
for %%f in (src\core\*.c src\platform\*.c src\gen\*.c src\par\*.c) do (
  %CC% %CSTRICT% -fvisibility=hidden %CPP% %HAVE% -c %%f -o %B%\obj\%%~nf.o
  if errorlevel 1 (echo FAIL compile %%f & set FAIL=1)
  set OBJS=!OBJS! %B%\obj\%%~nf.o
  if not "%MODE%"=="lib" (
    %CC% %CSTRICT% -DTOKS_BUILD_SHARED %CPP% %HAVE% -c %%f -o %B%\shobj\%%~nf.o
    if errorlevel 1 (echo FAIL compile shared %%f & set FAIL=1)
    set SHOBJS=!SHOBJS! %B%\shobj\%%~nf.o
  )
)
for %%f in (src\asm\x86_64\*.S) do (
  %CC% %CPP% -Isrc\asm\x86_64 -c %%f -o %B%\obj\%%~nf.S.o
  if errorlevel 1 (echo FAIL assemble %%f & set FAIL=1)
  set OBJS=!OBJS! %B%\obj\%%~nf.S.o
  set SHOBJS=!SHOBJS! %B%\obj\%%~nf.S.o
)
if exist %B%\libtoks.lib del %B%\libtoks.lib
"%TOKS_LLVM_BIN%\llvm-lib.exe" /nologo /out:%B%\libtoks.lib %OBJS%
if errorlevel 1 (echo FAIL libtoks.lib & set FAIL=1)
rem libtoks_img: the standard jpeg tables from the generator (a host program), then every src\img\*.c
%CC% -std=c17 -O2 -Isrc\img -DTIMG_ARCH_X86_64 -DTIMG_JPEG_COMPACT_TABLES -o %B%\img_gen\jpeg_tables.exe tools\gen\jpeg_tables.c
if errorlevel 1 (echo FAIL build jpeg_tables & set FAIL=1)
%B%\img_gen\jpeg_tables.exe > %B%\img_gen\jpeg_standard.inc
if errorlevel 1 (echo FAIL run jpeg_tables & set FAIL=1)
set IMGOBJS=
set IMGSHOBJS=
for %%f in (src\img\*.c) do (
  %CC% %IMGC% -fvisibility=hidden %IMGCPP% -c %%f -o %B%\img_obj\%%~nf.o
  if errorlevel 1 (echo FAIL compile %%f & set FAIL=1)
  set IMGOBJS=!IMGOBJS! %B%\img_obj\%%~nf.o
  if not "%MODE%"=="lib" (
    %CC% %IMGC% -DTOKS_BUILD_SHARED %IMGCPP% -c %%f -o %B%\img_shobj\%%~nf.o
    if errorlevel 1 (echo FAIL compile shared %%f & set FAIL=1)
    set IMGSHOBJS=!IMGSHOBJS! %B%\img_shobj\%%~nf.o
  )
)
rem src\img calls three of clang's builtins that link.exe has no library for (__udivti3: sniff.c's 128-bit divide;
rem __cpu_model and __cpu_features2: __builtin_cpu_supports). clang's own static builtins library (compiler-rt, in
rem its resource directory) goes into libtoks_img.lib whole, so whoever links it (cl, the wheel) needs nothing
rem of clang's, and onto toks_img.dll's link line; a link takes the two objects it needs, and no dll comes with them.
set RT=
for /f "delims=" %%i in ('%CC% -print-resource-dir') do set "RT=%%i"
set "RT=%RT%\lib\windows\clang_rt.builtins-x86_64.lib"
if not exist "%RT%" set "RT=%RT:\lib\windows\clang_rt.builtins-x86_64.lib=\lib\x86_64-pc-windows-msvc\clang_rt.builtins.lib%"
if not exist "%RT%" (echo FAIL no clang builtins library: "%RT%" & set FAIL=1)
if exist %B%\libtoks_img.lib del %B%\libtoks_img.lib
"%TOKS_LLVM_BIN%\llvm-lib.exe" /nologo /out:%B%\libtoks_img.lib %IMGOBJS% "%RT%"
if errorlevel 1 (echo FAIL libtoks_img.lib & set FAIL=1)
if "%MODE%"=="lib" goto end
%CC% -shared -o %B%\toks_img.dll %IMGSHOBJS% "%RT%"
if errorlevel 1 (echo FAIL toks_img.dll & set FAIL=1)
%CC% %CTEST% %IMGCPP% -o %B%\tests\test_img.exe tests\img\test_img.c %B%\libtoks_img.lib
if errorlevel 1 (echo FAIL build test_img & set FAIL=1)
%CC% %CTEST% %IMGCPP% -o %B%\tests\test_png_fast.exe tests\img\test_png_fast.c tests\img\png_exact.c %B%\libtoks_img.lib
if errorlevel 1 (echo FAIL build test_png_fast & set FAIL=1)
%CC% -shared -o %B%\toks.dll %SHOBJS%
if errorlevel 1 (echo FAIL toks.dll & set FAIL=1)
for %%t in (tests\c\*.c) do (
  %CC% %CTEST% %CPP% %HAVE% "-DTOKS_ASM_SOURCES=\"%ASMS%\"" -Itests\common -o %B%\tests\%%~nt.exe %%t tests\common\guard.c tests\common\abicheck_x86_64.S %B%\libtoks.lib
  if errorlevel 1 (echo FAIL build %%t & set FAIL=1)
)
set CHATOBJS=
for %%f in (src\chat\*.c) do (
  %CC% %CSTRICT% -fvisibility=hidden -Iinclude -Isrc\chat -D_CRT_SECURE_NO_WARNINGS -c %%f -o %B%\obj\chat_%%~nf.o
  if errorlevel 1 (echo FAIL compile %%f & set FAIL=1)
  set CHATOBJS=!CHATOBJS! %B%\obj\chat_%%~nf.o
)
if exist %B%\toks_chat.lib del %B%\toks_chat.lib
"%TOKS_LLVM_BIN%\llvm-lib.exe" /nologo /out:%B%\toks_chat.lib %CHATOBJS%
if errorlevel 1 (echo FAIL toks_chat.lib & set FAIL=1)
%CC% %CTEST% -Iinclude -D_CRT_SECURE_NO_WARNINGS -o %B%\tests\test_chat.exe tests\chat\test_chat.c %B%\toks_chat.lib %B%\libtoks.lib
if errorlevel 1 (echo FAIL build test_chat & set FAIL=1)
%CC% %CTEST% %CPP% -o %B%\tests\test_e2e_dll.exe tests\c\test_e2e.c %B%\toks.lib
if errorlevel 1 (echo FAIL build test_e2e_dll & set FAIL=1)
copy /y %B%\toks.dll %B%\tests\toks.dll >nul
for %%k in (c avx2 avx512) do (
  set HAVE=0
  if "%%k"=="c" set HAVE=1
  if exist src\asm\x86_64\k3_cl100k_%%k.S set HAVE=1
  if "!HAVE!"=="1" (
    %CC% %CTEST% %CPP% -Itests\common -DK3_SCAN=toks_k3_scan_cl100k_%%k -o %B%\tests\test_k3_%%k.exe tests\c\test_k3.c tests\common\guard.c %B%\libtoks.lib
    if errorlevel 1 (echo FAIL build test_k3_%%k & set FAIL=1)
    %CC% %CTEST% %CPP% -Itests\common -DK3_SCAN=toks_k3_scan_abi -DK3_TIER=toks_k3_scan_cl100k_%%k -o %B%\tests\test_k3_%%k_abi.exe tests\c\test_k3.c tests\k3\abi_k3.c tests\common\guard.c tests\common\abicheck_x86_64.S %B%\libtoks.lib
    if errorlevel 1 (echo FAIL build test_k3_%%k_abi & set FAIL=1)
    %CC% %CTEST% %CPP% -DK3_SCAN=toks_k3_scan_cl100k_%%k -o %B%\tests\k3check_%%k.exe tests\k3\check.c %B%\libtoks.lib
    if errorlevel 1 (echo FAIL build k3check_%%k & set FAIL=1)
    %CC% %CTEST% %CPP% -Itests\common -DK3_SCAN=toks_k3_scan_abi -DK3_TIER=toks_k3_scan_cl100k_%%k -o %B%\tests\k3check_%%k_abi.exe tests\k3\check.c tests\k3\abi_k3.c tests\common\abicheck_x86_64.S %B%\libtoks.lib
    if errorlevel 1 (echo FAIL build k3check_%%k_abi & set FAIL=1)
  )
)
:end
echo build.cmd: FAIL=%FAIL%
exit /b %FAIL%
