# toks for projects that build with CMake: add_subdirectory(toks), then link the target `toks` (alias toks::toks).
#
# The Makefile is the build of record: it is what `make test`, CI and the release use. This file compiles the same
# sources with the same flags; `make cmake-sync` (tools/ci/cmake_sync.py) fails when the two disagree on a source or
# a flag. docs/portable.md is the reader's view.
#
#   TOKS_PORTABLE       AUTO (default) | ON | OFF
#                       ON: the portable configuration: C only, no src/asm, TOKS_PORTABLE defined (docs/portable.md).
#                       OFF: the asm tier of the target isa, or a configure error where it cannot be built.
#                       AUTO: the asm tier where this tree builds and tests it and the toolchain assembles it, else
#                       the portable configuration, with the reason in the configure log.
#   TOKS_LIBRARY_TYPE   STATIC (default; SHARED when BUILD_SHARED_LIBS) | SHARED | OBJECT
#   TOKS_BUILD_TESTS    tests/c as executables and ctest tests, run from this directory (default: ON when toks is
#                       the top-level project)
#   TOKS_WARNINGS       the Makefile's warning set as errors; cl: /W3, reported (default: ON for clang when top-level)
#   TOKS_C_OPT          the optimization flags of the library (default: the Makefile's -O3; /O2 for cl and
#                       clang-cl); empty leaves CMAKE_BUILD_TYPE's
#   TOKS_ASM_COMPILER   cl only, x86-64: a clang-cl that assembles src/asm while cl compiles the C (the objects are
#                       coff with the win64 abi either way); empty (default): cl builds the portable configuration
#
# What picks the asm tier under AUTO (TOKS_ASM_WHY in the configure log says which rule decided):
#   linux, macos        arm64 (neon) and x86-64 (avx2) with gcc or clang, when a probe build assembles the kernels
#   macos universal     CMAKE_OSX_ARCHITECTURES = arm64;x86_64: each slice gets its own isa's kernels
#   windows x86-64      clang, clang-cl or mingw gcc (the .S files are GNU syntax: cl has no assembler for them),
#                       and cl when TOKS_ASM_COMPILER names a clang-cl
#   anything else       portable: cl, windows arm64, any other 64-bit little-endian isa, any other os
# A 32-bit or big-endian target is not supported: an embedding project then gets no `toks` target (and a line in the
# configure log), a build of toks itself an error.
# libtoks_img (src/img) is not built here: the Makefile builds it.
cmake_minimum_required(VERSION 3.16)

file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/include/toks.h" TOKS_VERSION_LINE REGEX "^#define TOKS_VERSION +\"")
string(REGEX REPLACE "^#define TOKS_VERSION +\"([0-9.]+)\".*$" "\\1" TOKS_VERSION "${TOKS_VERSION_LINE}")
project(toks VERSION "${TOKS_VERSION}" LANGUAGES C)

if (CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(TOKS_TOP_LEVEL ON)
else()
    set(TOKS_TOP_LEVEL OFF)
endif()
if (TOKS_TOP_LEVEL AND CMAKE_C_COMPILER_ID MATCHES "Clang")
    set(TOKS_WARNINGS_DEFAULT ON)
else()
    set(TOKS_WARNINGS_DEFAULT OFF)
endif()
if (BUILD_SHARED_LIBS)
    set(TOKS_LIBRARY_TYPE_DEFAULT SHARED)
else()
    set(TOKS_LIBRARY_TYPE_DEFAULT STATIC)
endif()

set(TOKS_PORTABLE "AUTO" CACHE STRING "AUTO, ON (C only, no asm) or OFF (the asm tier or an error)")
set_property(CACHE TOKS_PORTABLE PROPERTY STRINGS AUTO ON OFF)
set(TOKS_LIBRARY_TYPE "${TOKS_LIBRARY_TYPE_DEFAULT}" CACHE STRING "STATIC, SHARED or OBJECT")
set_property(CACHE TOKS_LIBRARY_TYPE PROPERTY STRINGS STATIC SHARED OBJECT)
option(TOKS_BUILD_TESTS "build tests/c and register them with ctest" ${TOKS_TOP_LEVEL})
option(TOKS_WARNINGS "the Makefile's warning set as errors (cl: /W3, reported)" ${TOKS_WARNINGS_DEFAULT})

# ---- targets toks cannot be built for -----------------------------------------------------------------------------
# src/platform/compiler.h refuses them at compile time; here an embedding project gets no target instead of a broken
# one (test it with `if (TARGET toks::toks)`), and a build of toks itself stops.
set(TOKS_UNSUPPORTED "")
if (CMAKE_SIZEOF_VOID_P AND NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(TOKS_UNSUPPORTED "a 32-bit target (the table layouts are for 8-byte pointers)")
elseif (CMAKE_C_BYTE_ORDER STREQUAL "BIG_ENDIAN")        # CMake 3.20; before it the compile stops
    set(TOKS_UNSUPPORTED "a big-endian target (the table formats and loads are little-endian)")
endif()
if (TOKS_UNSUPPORTED AND TOKS_TOP_LEVEL)
    message(FATAL_ERROR "toks: cannot be built for ${TOKS_UNSUPPORTED}")
elseif (TOKS_UNSUPPORTED)
    message(STATUS "toks ${TOKS_VERSION}: not built: ${TOKS_UNSUPPORTED}")
    return()
endif()

# ---- the compiler family ------------------------------------------------------------------------------------------
# TOKS_CC: gnu (gcc, clang with the gnu driver), clangcl (clang with cl's command line) or msvc (cl)
if (CMAKE_C_COMPILER_ID STREQUAL "MSVC")
    set(TOKS_CC msvc)
elseif (CMAKE_C_COMPILER_ID MATCHES "Clang" AND CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(TOKS_CC clangcl)
elseif (CMAKE_C_COMPILER_ID MATCHES "Clang|GNU")
    set(TOKS_CC gnu)
else()
    set(TOKS_CC other)
endif()
if (TOKS_CC STREQUAL "msvc" AND MSVC_VERSION LESS 1928)
    message(FATAL_ERROR "toks: cl ${CMAKE_C_COMPILER_VERSION} has no /std:c17 (needs Visual Studio 2019 16.8 or later)")
endif()
if (TOKS_CC MATCHES "msvc|clangcl")
    set(TOKS_C_OPT_DEFAULT "/O2")
elseif (TOKS_CC STREQUAL "gnu")
    set(TOKS_C_OPT_DEFAULT "-O3")
else()
    set(TOKS_C_OPT_DEFAULT "")                           # a compiler this file does not know: the build type's flags
endif()
set(TOKS_C_OPT "${TOKS_C_OPT_DEFAULT}" CACHE STRING "the library's optimization flags; empty: the build type's")
set(TOKS_ASM_COMPILER "" CACHE STRING "cl only: a clang-cl to assemble src/asm with; empty: cl builds portable")
# TOKS_ASM_MODE: how a .S becomes an object. language: a source of CMake's ASM language (gcc, clang). command: one
# clang-cl command a file (clang-cl, and cl with TOKS_ASM_COMPILER): the Visual Studio generators know no ASM
# language, and clang-cl takes a .S as it stands (/c in, /Fo out). none: no assembler here.
if (TOKS_CC STREQUAL "gnu")
    set(TOKS_ASM_MODE language)
elseif (TOKS_CC STREQUAL "clangcl")
    set(TOKS_ASM_MODE command)
    set(TOKS_ASM_CL "${CMAKE_C_COMPILER}")
elseif (TOKS_CC STREQUAL "msvc" AND TOKS_ASM_COMPILER)
    set(TOKS_ASM_MODE command)
    set(TOKS_ASM_CL "${TOKS_ASM_COMPILER}")
else()
    set(TOKS_ASM_MODE none)
endif()

# ---- the isas of the build ----------------------------------------------------------------------------------------
# TOKS_ISAS: arm64, x86_64 or other, one per architecture the compiler is asked for (macos universal: several)
function(toks_isa_of proc out)
    string(TOLOWER "${proc}" p)
    if (p MATCHES "^(aarch64|arm64)$")
        set(${out} arm64 PARENT_SCOPE)
    elseif (p MATCHES "^(x86_64|amd64|x64)$")
        set(${out} x86_64 PARENT_SCOPE)
    else()
        set(${out} other PARENT_SCOPE)
    endif()
endfunction()

set(TOKS_PROCS "")
if (CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND CMAKE_OSX_ARCHITECTURES)
    set(TOKS_PROCS ${CMAKE_OSX_ARCHITECTURES})
elseif (CMAKE_C_COMPILER_ARCHITECTURE_ID)                # cl and clang-cl: what the compiler targets (-A, vcvars)
    set(TOKS_PROCS "${CMAKE_C_COMPILER_ARCHITECTURE_ID}")
elseif (CMAKE_GENERATOR_PLATFORM)
    set(TOKS_PROCS "${CMAKE_GENERATOR_PLATFORM}")
else()
    set(TOKS_PROCS "${CMAKE_SYSTEM_PROCESSOR}")
endif()
set(TOKS_ISAS "")
foreach (P ${TOKS_PROCS})
    toks_isa_of("${P}" I)
    list(APPEND TOKS_ISAS ${I})
endforeach()
list(REMOVE_DUPLICATES TOKS_ISAS)
list(LENGTH TOKS_ISAS TOKS_N_ISA)

# ---- asm or portable ----------------------------------------------------------------------------------------------
set(TOKS_INC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/core
             ${CMAKE_CURRENT_SOURCE_DIR}/src/platform)

# TOKS_ASM_MODE command: the clang-cl command of one .S. clang-cl leaves the preprocessed source as <name>.asm in its
# working directory, so each command runs in toks_asm/.
function(toks_clangcl_asm_command out_cmd isa)
    set(cmd "${TOKS_ASM_CL}")
    if (CMAKE_C_COMPILER_TARGET AND TOKS_CC STREQUAL "clangcl")
        list(APPEND cmd "--target=${CMAKE_C_COMPILER_TARGET}")
    elseif (isa STREQUAL "arm64")                       # said outright: a generator's own flags do not reach here
        list(APPEND cmd --target=aarch64-pc-windows-msvc)
    else()
        list(APPEND cmd --target=x86_64-pc-windows-msvc)
    endif()
    list(APPEND cmd /nologo /c)                         # the caller adds /Fo<object> -- <source>
    foreach (D ${TOKS_INC} ${CMAKE_CURRENT_SOURCE_DIR}/src/asm/${isa})
        list(APPEND cmd "-I${D}")
    endforeach()
    set(${out_cmd} ${cmd} PARENT_SCOPE)
endfunction()

# the probe: does this toolchain assemble every kernel of an isa? (another assembler, or an older one, may not);
# the compiler is run as the build will run it, on each k*.S, and the first failure's output is kept
function(toks_asm_probe isa out_ok out_log)
    file(GLOB KS ${CMAKE_CURRENT_SOURCE_DIR}/src/asm/${isa}/k*.S)
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/toks_asmprobe)
    if (TOKS_ASM_MODE STREQUAL "command")
        toks_clangcl_asm_command(cmd ${isa})
        set(out_flag "/Fo${CMAKE_CURRENT_BINARY_DIR}/toks_asmprobe/probe.obj" --)
    else()
        set(cmd "${CMAKE_C_COMPILER}")
        if (CMAKE_C_COMPILER_TARGET)
            list(APPEND cmd "--target=${CMAKE_C_COMPILER_TARGET}")
        endif()
        if (CMAKE_SYSROOT)
            list(APPEND cmd "--sysroot=${CMAKE_SYSROOT}")
        endif()
        if (CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND CMAKE_OSX_ARCHITECTURES)
            list(APPEND cmd -arch ${isa})
        endif()
        separate_arguments(user_flags NATIVE_COMMAND "${CMAKE_C_FLAGS}")
        list(APPEND cmd ${user_flags})
        foreach (D ${TOKS_INC} ${CMAKE_CURRENT_SOURCE_DIR}/src/asm/${isa})
            list(APPEND cmd "-I${D}")
        endforeach()
        list(APPEND cmd -c)
        set(out_flag -o ${CMAKE_CURRENT_BINARY_DIR}/toks_asmprobe/probe.o)
    endif()
    set(${out_ok} ON PARENT_SCOPE)
    set(${out_log} "" PARENT_SCOPE)
    foreach (K ${KS})
        execute_process(COMMAND ${cmd} ${out_flag} "${K}" WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/toks_asmprobe
                        RESULT_VARIABLE rc OUTPUT_VARIABLE log ERROR_VARIABLE log)
        if (NOT rc EQUAL 0)
            set(${out_ok} OFF PARENT_SCOPE)
            set(${out_log} "${cmd} ${K}\n${log}" PARENT_SCOPE)
            return()
        endif()
    endforeach()
endfunction()

set(TOKS_ASM OFF)
set(TOKS_ASM_WHY "")
if (TOKS_PORTABLE STREQUAL "ON")
    set(TOKS_ASM_WHY "TOKS_PORTABLE=ON")
elseif (NOT TOKS_PORTABLE MATCHES "^(AUTO|OFF)$")
    message(FATAL_ERROR "toks: TOKS_PORTABLE is AUTO, ON or OFF, not '${TOKS_PORTABLE}'")
elseif ("other" IN_LIST TOKS_ISAS OR TOKS_N_ISA EQUAL 0)
    set(TOKS_ASM_WHY "no asm tier for '${TOKS_PROCS}' (arm64 and x86-64 have one)")
elseif (TOKS_CC STREQUAL "msvc" AND TOKS_ASM_MODE STREQUAL "none")
    set(TOKS_ASM_WHY "cl has no assembler for GNU-syntax .S files (clang-cl has: TOKS_ASM_COMPILER)")
elseif (TOKS_ASM_MODE STREQUAL "none")
    set(TOKS_ASM_WHY "the asm tiers are built with gcc or clang, not ${CMAKE_C_COMPILER_ID}")
elseif (NOT CMAKE_SYSTEM_NAME MATCHES "^(Linux|Darwin|Windows)$" AND TOKS_PORTABLE STREQUAL "AUTO")
    set(TOKS_ASM_WHY "the asm tiers are tested on linux, macos and windows, not ${CMAKE_SYSTEM_NAME} (TOKS_PORTABLE=OFF builds them)")
elseif (CMAKE_SYSTEM_NAME STREQUAL "Windows" AND NOT TOKS_ISAS STREQUAL "x86_64" AND TOKS_PORTABLE STREQUAL "AUTO")
    set(TOKS_ASM_WHY "the neon kernels have never run on windows arm64 (TOKS_PORTABLE=OFF builds them)")
elseif (TOKS_N_ISA GREATER 1 AND NOT CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    set(TOKS_ASM_WHY "several architectures in one build outside macos")
else()
    set(TOKS_PROBE_OK ON)
    foreach (I ${TOKS_ISAS})
        toks_asm_probe(${I} ISA_OK ISA_LOG)
        if (NOT ISA_OK)
            set(TOKS_PROBE_OK OFF)
            file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/toks_asmprobe/probe.log "${ISA_LOG}")
        endif()
    endforeach()
    if (TOKS_PROBE_OK)
        set(TOKS_ASM ON)
        set(TOKS_ASM_WHY "the toolchain assembles src/asm for ${TOKS_ISAS}")
    else()
        set(TOKS_ASM_WHY "this toolchain does not assemble src/asm: ${CMAKE_CURRENT_BINARY_DIR}/toks_asmprobe/probe.log")
    endif()
endif()
if (TOKS_PORTABLE STREQUAL "OFF" AND NOT TOKS_ASM)
    message(FATAL_ERROR "toks: TOKS_PORTABLE=OFF, but the asm tier cannot be built: ${TOKS_ASM_WHY}")
endif()

# ---- sources ------------------------------------------------------------------------------------------------------
file(GLOB TOKS_C CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/src/core/*.c ${CMAKE_CURRENT_SOURCE_DIR}/src/platform/*.c
     ${CMAKE_CURRENT_SOURCE_DIR}/src/gen/*.c ${CMAKE_CURRENT_SOURCE_DIR}/src/par/*.c)

# every kernel source joins the dispatch as TOKS_HAVE_<NAME>=1 (the Makefile's rule: k5_avx2.S -> TOKS_HAVE_K5_AVX2);
# TOKS_ASM_SOURCES is the list test_tier checks the wiring against
set(TOKS_S "")                      # what the library compiles: the .S files, or their per-arch wrappers
set(TOKS_ASM_OBJS "")               # clang-cl: the objects of the .S files
set(TOKS_HAVE "")                   # one isa: the definitions
set(TOKS_FORCED_HEADER "")          # several isas: a header with the definitions of each, included by every C file
set(TOKS_UNIVERSAL OFF)
if (TOKS_ASM)
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/toks_asm)
    if (TOKS_N_ISA GREATER 1)
        set(TOKS_UNIVERSAL ON)
    endif()
    if (TOKS_ASM_MODE STREQUAL "language")
        enable_language(ASM)
    endif()
    set(TOKS_HDR "/* generated by toks's CMakeLists.txt: the asm kernels of this build, per architecture */\n")
    foreach (I ${TOKS_ISAS})
        file(GLOB ISA_S CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/asm/${I}/*.S)
        set(ISA_HAVE "")
        set(ISA_LIST "")
        foreach (S ${ISA_S})
            get_filename_component(N ${S} NAME_WE)
            get_filename_component(F ${S} NAME)
            list(APPEND ISA_LIST ${F})
            if (N MATCHES "^k")
                string(TOUPPER ${N} U)
                list(APPEND ISA_HAVE TOKS_HAVE_${U}=1)
            endif()
        endforeach()
        string(REPLACE ";" " " ISA_LIST_STR "${ISA_LIST}")
        set(TOKS_ASM_SOURCES_${I} "${ISA_LIST_STR}")
        if (I STREQUAL "arm64")
            set(ISA_IF "defined(__aarch64__) || defined(_M_ARM64)")
        else()
            set(ISA_IF "defined(__x86_64__) || defined(_M_X64)")
        endif()
        string(APPEND TOKS_HDR "#if ${ISA_IF}\n")
        if (TOKS_UNIVERSAL)
            foreach (H ${ISA_HAVE})
                string(REPLACE "=" " " H "${H}")
                string(APPEND TOKS_HDR "#  define ${H}\n")
            endforeach()
        else()
            set(TOKS_HAVE ${ISA_HAVE})
        endif()
        string(APPEND TOKS_HDR "#  define TOKS_ASM_SOURCES \"${ISA_LIST_STR}\"\n#endif\n")

        if (TOKS_ASM_MODE STREQUAL "command")
            toks_clangcl_asm_command(ASM_CMD ${I})
            foreach (S ${ISA_S})
                get_filename_component(N ${S} NAME_WE)
                set(O ${CMAKE_CURRENT_BINARY_DIR}/toks_asm/${N}.obj)
                add_custom_command(OUTPUT ${O}
                    COMMAND ${ASM_CMD} "/Fo${O}" -- "${S}"
                    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/toks_asm
                    DEPENDS ${S} ${CMAKE_CURRENT_SOURCE_DIR}/src/asm/${I}/asm.h ${CMAKE_CURRENT_SOURCE_DIR}/src/core/layout.h
                    COMMENT "toks: assembling ${N}.S (clang-cl)" VERBATIM)
                list(APPEND TOKS_ASM_OBJS ${O})
            endforeach()
        elseif (TOKS_UNIVERSAL)
            # one compile serves every slice, so each kernel is wrapped: its own slice gets it, the others nothing
            foreach (S ${ISA_S})
                get_filename_component(N ${S} NAME_WE)
                set(W ${CMAKE_CURRENT_BINARY_DIR}/toks_asm/${I}_${N}.S)
                file(GENERATE OUTPUT ${W} CONTENT "#if ${ISA_IF}\n#include \"${S}\"\n#endif\n")
                list(APPEND TOKS_S ${W})
            endforeach()
        else()
            list(APPEND TOKS_S ${ISA_S})
        endif()
    endforeach()
    if (TOKS_ASM_OBJS)
        add_custom_target(toks_asm_objects DEPENDS ${TOKS_ASM_OBJS})
    endif()
    set(TOKS_FORCED_HEADER ${CMAKE_CURRENT_BINARY_DIR}/toks_asm/toks_build.h)
    file(GENERATE OUTPUT ${TOKS_FORCED_HEADER} CONTENT "${TOKS_HDR}")
endif()

# ---- flags --------------------------------------------------------------------------------------------------------
# The Makefile's CSTRICT without its warnings: the code is written for wrapping signed arithmetic and no type-based
# aliasing, and for memcmp / strlen never becoming bcmp / a libc strlen call. cl has neither switch: it does no
# type-based aliasing, and docs/portable.md says what stands in for -fwrapv there.
set(TOKS_C_FLAGS "")
set(TOKS_TEST_FLAGS "")
set(TOKS_WARN_FLAGS "")
if (TOKS_CC STREQUAL "gnu")
    set(TOKS_C_FLAGS -fno-strict-aliasing -fwrapv -fno-builtin-strlen -fno-builtin-bcmp)
    set(TOKS_TEST_FLAGS -O2 -fno-strict-aliasing -fwrapv)
    set(TOKS_WARN_FLAGS -Wall -Wextra -Wconversion -Wsign-conversion -Werror)
    set(TOKS_TEST_WARN_FLAGS -Wall -Wextra -Werror)
elseif (TOKS_CC STREQUAL "clangcl")
    set(TOKS_C_FLAGS /std:c17 /clang:-fno-strict-aliasing /clang:-fwrapv /clang:-fno-builtin-strlen /clang:-fno-builtin-bcmp)
    set(TOKS_TEST_FLAGS /std:c17 /O2 /clang:-fno-strict-aliasing /clang:-fwrapv)
    set(TOKS_WARN_FLAGS /clang:-Wall /clang:-Wextra /clang:-Wconversion /clang:-Wsign-conversion /WX)
    set(TOKS_TEST_WARN_FLAGS /clang:-Wall /clang:-Wextra /WX)
elseif (TOKS_CC STREQUAL "msvc")
    set(TOKS_C_FLAGS /std:c17)
    set(TOKS_TEST_FLAGS /std:c17 /O2)
    set(TOKS_WARN_FLAGS /W3)
    set(TOKS_TEST_WARN_FLAGS /W3)
endif()
separate_arguments(TOKS_C_OPT_LIST NATIVE_COMMAND "${TOKS_C_OPT}")

# the Makefile's hardening on linux; the asm carries its own endbr64 / bti c landing pads
set(TOKS_HARDEN "")
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND TOKS_CC STREQUAL "gnu" AND TOKS_N_ISA EQUAL 1)
    if (TOKS_ISAS STREQUAL "x86_64")
        set(TOKS_HARDEN -fcf-protection=full)
    elseif (TOKS_ISAS STREQUAL "arm64")
        set(TOKS_HARDEN -mbranch-protection=bti)
    endif()
endif()

if (NOT WIN32)
    find_package(Threads REQUIRED)
endif()

# what every compile of toks's C needs, the library's and the tests'
function(toks_common target)
    target_include_directories(${target} PRIVATE ${TOKS_INC})
    if (NOT TOKS_ASM)
        target_compile_definitions(${target} PRIVATE TOKS_PORTABLE=1)
    elseif (TOKS_UNIVERSAL)
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:C>:SHELL:-include ${TOKS_FORCED_HEADER}>")
    else()
        target_compile_definitions(${target} PRIVATE "$<$<COMPILE_LANGUAGE:C>:${TOKS_HAVE}>")
    endif()
    if (WIN32)
        # the ucrt marks fopen / getenv / sscanf deprecated ("use fopen_s")
        target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    if (TOKS_HARDEN)
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:C>:${TOKS_HARDEN}>")
    endif()
    if (NOT TOKS_CC MATCHES "msvc|clangcl")           # cl and clang-cl: /std:c17 in the flags below
        if (CMAKE_VERSION VERSION_LESS 3.21)             # C_STANDARD 17 is CMake 3.21's; C11 is the same language here
            set_target_properties(${target} PROPERTIES C_STANDARD 11)
        else()
            set_target_properties(${target} PROPERTIES C_STANDARD 17)
        endif()
        set_target_properties(${target} PROPERTIES C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    endif()
endfunction()

function(toks_add_library target type)
    if (TOKS_ASM_OBJS AND type STREQUAL "OBJECT")
        # an object library does not carry objects it did not compile: the asm objects reach whoever links the
        # target as link items. A project that takes $<TARGET_OBJECTS:toks> instead also links
        # $<TARGET_PROPERTY:toks,TOKS_ASM_OBJECTS> and depends on the target.
        add_library(${target} OBJECT ${TOKS_C})
        target_link_libraries(${target} INTERFACE ${TOKS_ASM_OBJS})
        set_target_properties(${target} PROPERTIES TOKS_ASM_OBJECTS "${TOKS_ASM_OBJS}")
    else()
        add_library(${target} ${type} ${TOKS_C} ${TOKS_S} ${TOKS_ASM_OBJS})
    endif()
    toks_common(${target})
    if (TOKS_ASM_OBJS)
        set_source_files_properties(${TOKS_ASM_OBJS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
        add_dependencies(${target} toks_asm_objects)
    endif()
    if (TOKS_ASM AND TOKS_ASM_MODE STREQUAL "language" AND NOT TOKS_UNIVERSAL)
        target_include_directories(${target} PRIVATE
                                   "$<$<COMPILE_LANGUAGE:ASM>:${CMAKE_CURRENT_SOURCE_DIR}/src/asm/${TOKS_ISAS}>")
    endif()
    target_include_directories(${target} PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                                                $<INSTALL_INTERFACE:include>)
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:C>:${TOKS_C_OPT_LIST};${TOKS_C_FLAGS}>")
    if (TOKS_WARNINGS)
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:C>:${TOKS_WARN_FLAGS}>")
    elseif (TOKS_CC STREQUAL "gnu")
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:C>:-w>")
    endif()
    set_target_properties(${target} PROPERTIES C_VISIBILITY_PRESET hidden POSITION_INDEPENDENT_CODE ON)
    if (type STREQUAL "SHARED")
        target_compile_definitions(${target} PRIVATE TOKS_BUILD_SHARED)
    endif()
    # threads exist only in src/par (toks_par); the core is compiled without them
    if (WIN32)
        target_link_libraries(${target} PUBLIC synchronization)      # WaitOnAddress
    else()
        set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/src/par/par.c PROPERTIES COMPILE_OPTIONS -pthread)
        target_link_libraries(${target} PUBLIC Threads::Threads)
    endif()
endfunction()

if (NOT TOKS_LIBRARY_TYPE MATCHES "^(STATIC|SHARED|OBJECT)$")
    message(FATAL_ERROR "toks: TOKS_LIBRARY_TYPE is STATIC, SHARED or OBJECT, not '${TOKS_LIBRARY_TYPE}'")
endif()
toks_add_library(toks ${TOKS_LIBRARY_TYPE})
add_library(toks::toks ALIAS toks)

if (TOKS_ASM)
    message(STATUS "toks ${TOKS_VERSION}: asm tier for ${TOKS_ISAS} (${TOKS_ASM_WHY}; ${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION})")
else()
    message(STATUS "toks ${TOKS_VERSION}: portable, C only (${TOKS_ASM_WHY}; ${CMAKE_C_COMPILER_ID} ${CMAKE_C_COMPILER_VERSION})")
endif()

if (TOKS_TOP_LEVEL AND NOT TOKS_LIBRARY_TYPE STREQUAL "OBJECT")
    include(GNUInstallDirs)
    install(TARGETS toks ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
                         RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    install(FILES include/toks.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()

# ---- tests --------------------------------------------------------------------------------------------------------
# tests/c, as the Makefile builds them: each links the static library (they reach the core's internal symbols and some
# stand in for the platform layer), and runs from this directory. The executables land in <build>/tests.
if (TOKS_BUILD_TESTS)
    enable_testing()
    # the tests run from the source root and keep their scratch files under its build/ (ignored by git), which a
    # Makefile build creates on the way: test_par's fake cgroup tree needs it to exist
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build)
    if (TOKS_LIBRARY_TYPE STREQUAL "STATIC")
        set(TOKS_TEST_LIB toks)
    else()
        toks_add_library(toks_static STATIC)
        set(TOKS_TEST_LIB toks_static)
    endif()

    set(TOKS_TEST_COMMON ${CMAKE_CURRENT_SOURCE_DIR}/tests/common/guard.c)
    set(TOKS_TEST_OBJS "")
    if (TOKS_ASM)
        foreach (I ${TOKS_ISAS})
            set(S ${CMAKE_CURRENT_SOURCE_DIR}/tests/common/abicheck_${I}.S)
            if (TOKS_ASM_MODE STREQUAL "command")
                toks_clangcl_asm_command(ASM_CMD ${I})
                set(O ${CMAKE_CURRENT_BINARY_DIR}/toks_asm/abicheck_${I}.obj)
                add_custom_command(OUTPUT ${O}
                    COMMAND ${ASM_CMD} "/Fo${O}" -- "${S}"
                    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/toks_asm
                    DEPENDS ${S} COMMENT "toks: assembling abicheck_${I}.S (clang-cl)" VERBATIM)
                add_custom_target(toks_abicheck_obj DEPENDS ${O})
                list(APPEND TOKS_TEST_OBJS ${O})
            elseif (TOKS_UNIVERSAL)
                if (I STREQUAL "arm64")
                    set(ISA_IF "defined(__aarch64__)")
                else()
                    set(ISA_IF "defined(__x86_64__)")
                endif()
                set(W ${CMAKE_CURRENT_BINARY_DIR}/toks_asm/abicheck_${I}.S)
                file(GENERATE OUTPUT ${W} CONTENT "#if ${ISA_IF}\n#include \"${S}\"\n#endif\n")
                list(APPEND TOKS_TEST_COMMON ${W})
            else()
                list(APPEND TOKS_TEST_COMMON ${S})
            endif()
        endforeach()
    endif()

    function(toks_add_test name source)
        add_executable(${name} ${source} ${TOKS_TEST_COMMON} ${TOKS_TEST_OBJS})
        toks_common(${name})
        if (TOKS_TEST_OBJS)
            set_source_files_properties(${TOKS_TEST_OBJS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
            add_dependencies(${name} toks_abicheck_obj)
        endif()
        target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/common)
        target_compile_options(${name} PRIVATE "$<$<COMPILE_LANGUAGE:C>:${TOKS_TEST_FLAGS}>")
        if (TOKS_WARNINGS OR TOKS_CC STREQUAL "msvc")
            target_compile_options(${name} PRIVATE "$<$<COMPILE_LANGUAGE:C>:${TOKS_TEST_WARN_FLAGS}>")
        endif()
        if (TOKS_ASM AND NOT TOKS_UNIVERSAL)            # the wiring list; a universal build's is in its forced header
            if (TOKS_ASM_MODE STREQUAL "command")
                target_compile_options(${name} PRIVATE "/FI${TOKS_FORCED_HEADER}")
            else()
                target_compile_options(${name} PRIVATE "$<$<COMPILE_LANGUAGE:C>:SHELL:-include ${TOKS_FORCED_HEADER}>")
            endif()
        endif()
        target_link_libraries(${name} PRIVATE ${TOKS_TEST_LIB})
        foreach (CFG "" _DEBUG _RELEASE _RELWITHDEBINFO _MINSIZEREL)
            set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY${CFG} ${CMAKE_CURRENT_BINARY_DIR}/tests)
        endforeach()
        add_test(NAME ${name} COMMAND ${name} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    endfunction()

    file(GLOB TOKS_TESTS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/c/*.c)
    foreach (T ${TOKS_TESTS})
        get_filename_component(N ${T} NAME_WE)
        toks_add_test(${N} ${T})
    endforeach()
    # test_stall times input classes against each other: alone, as the Makefile runs it after everything else
    set_tests_properties(test_stall PROPERTIES RUN_SERIAL TRUE)

    # test_bpe once more per asm tier with K5 / K6 kernels (the Makefile's BPE_TIERS), one isa only
    if (TOKS_ASM AND NOT TOKS_UNIVERSAL)
        if (TOKS_ISAS STREQUAL "arm64")
            set(TOKS_TIERS neon)
        else()
            set(TOKS_TIERS avx2 avx512)
        endif()
        foreach (TIER ${TOKS_TIERS})
            set(HAS_K5 OFF)
            set(HAS_K6 OFF)
            if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/asm/${TOKS_ISAS}/k5_${TIER}.S)
                set(HAS_K5 ON)
            endif()
            if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/src/asm/${TOKS_ISAS}/k6_${TIER}.S)
                set(HAS_K6 ON)
            endif()
            if (HAS_K5 OR HAS_K6)
                string(TOUPPER ${TIER} UTIER)
                toks_add_test(test_bpe_${TIER} ${CMAKE_CURRENT_SOURCE_DIR}/tests/c/test_bpe.c)
                target_compile_definitions(test_bpe_${TIER} PRIVATE "TEST_BPE_TIER=\"${TIER}\""
                                           TEST_BPE_FEAT=TOKS_FEAT_${UTIER}_TIER)
                if (HAS_K6)
                    target_compile_definitions(test_bpe_${TIER} PRIVATE K6_BPE=toks_k6_bpe_${TIER})
                endif()
                if (HAS_K5)
                    target_compile_definitions(test_bpe_${TIER} PRIVATE K5_ENCODE=toks_k5_encode_${TIER})
                endif()
            endif()
        endforeach()
    endif()

    # windows: the dll, and test_e2e against it through the public header alone (tools\win\build.cmd's test_e2e_dll)
    if (WIN32)
        toks_add_library(toks_dll SHARED)
        set_target_properties(toks_dll PROPERTIES OUTPUT_NAME toks)
        add_executable(test_e2e_dll ${CMAKE_CURRENT_SOURCE_DIR}/tests/c/test_e2e.c)
        toks_common(test_e2e_dll)
        target_compile_options(test_e2e_dll PRIVATE ${TOKS_TEST_FLAGS})
        target_link_libraries(test_e2e_dll PRIVATE toks_dll)
        foreach (CFG "" _DEBUG _RELEASE _RELWITHDEBINFO _MINSIZEREL)   # the dll beside its test; its import library too
            set_target_properties(test_e2e_dll toks_dll PROPERTIES     # (toks.lib is the static library's name)
                                  RUNTIME_OUTPUT_DIRECTORY${CFG} ${CMAKE_CURRENT_BINARY_DIR}/tests
                                  ARCHIVE_OUTPUT_DIRECTORY${CFG} ${CMAKE_CURRENT_BINARY_DIR}/tests)
        endforeach()
        add_test(NAME test_e2e_dll COMMAND test_e2e_dll WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
endif()
