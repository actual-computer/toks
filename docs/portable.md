# The portable configuration, cl and clang-cl, and the CMake build

toks is C plus hand-written kernels in GNU-syntax assembly for arm64 and x86-64. Every kernel has a C twin (the
scalar tier, docs/kernels.md) that returns the same bytes, so the library never needed the assembly to be exact:
it needed it to be fast. This page is about building toks where the assembly cannot be built, or is not wanted:

- **the portable configuration**: the library from its C alone, on any 64-bit little-endian target with a C11
  compiler;
- **cl and clang-cl**: what the C sources needed to compile with Microsoft's compilers, and what is and is not
  verified there;
- **the asm kernels on Windows** with clang-cl, with cl, and what a MASM port would take;
- **`CMakeLists.txt`**: the reference build for projects that embed toks with CMake;
- **speed**: what the portable configuration costs against the asm tier;
- **the Windows release build** (§7): what `tools\win\build.cmd` ships as the bundle and the wheel, libtoks_img
  included.

## 1. The portable configuration

It is the library built from `src/core`, `src/platform`, `src/gen` and `src/par` with **no file from `src/asm`
and no `TOKS_HAVE_<KERNEL>` definition**, and `TOKS_PORTABLE` defined. With no kernel named, every call site in
`src/core/kernels.h` binds the C twin, `toks_load` offers the scalar tier alone (`toks_info` says
`TOKS_TIER_SCALAR`; asking for another tier is `TOKS_E_TIER`, as for any tier a build lacks), and the ids are the
ones every asm tier returns. Nothing else differs: the same tables, the same scratch layout, the same ABI.

How it is selected:

| build | portable when |
|---|---|
| `make PORTABLE=1` | asked for; builds into `build/<os>-<isa>-portable/` |
| `make TARGET=<triple>` | the triple's isa is neither arm64 nor x86-64: always (it used to be an error) |
| CMake, `-DTOKS_PORTABLE=ON` | asked for |
| CMake, `-DTOKS_PORTABLE=AUTO` (default) | the asm tier is not one this tree builds and tests for the target, or the toolchain does not assemble it (§4) |
| your own build | compile the four directories' `.c` files with `-DTOKS_PORTABLE=1` and no `.S`; flags in §4 |

`TOKS_PORTABLE` itself changes no code path: the configuration is the absence of the kernels. The definition makes
it explicit and checkable: `src/core/kernels.h` refuses a build that sets it and also names a kernel of an asm tier,
and the tests use it to know that no asm exists (below).

What it needs from the target:

- **Little-endian.** The table formats, the hashes and every unaligned load are little-endian by definition and are
  read through the host's byte order. A big-endian build would compile and return other ids, so `compiler.h` stops it
  with an `#error` (s390x, big-endian powerpc64).
- **64-bit.** `layout.h` pins the offsets of the tables and argument structs that the C and the asm share, for 8-byte
  pointers; a 32-bit target (armv7, i686, wasm32) fails its static assertions, and `compiler.h` says so first. Lifting
  this means a second layout for the C-only build and a 32-bit machine to run the suite on; neither exists here.

  These two are where toks is still off. An embedding CMake project gets no `toks` target there (§4).
- **A C11 compiler** with `<stdint.h>`. Everything beyond ISO C is in `src/platform/compiler.h` and
  `src/par/atomic.h` (§2); `compiler.h` has an ISO C spelling of each thing for any other compiler, and `atomic.h`
  is C11 `<stdatomic.h>` everywhere but cl.
- **An OS the platform layer knows**: Win32, or POSIX with `mmap`. `src/platform` and `src/par` are the only files
  that touch the OS.
- An isa that is neither arm64 nor x86-64 reports no cpu feature (`toks_cpu_features` returns 0); so does arm64 on an
  OS without a feature probe (the probes are for linux, macos and windows). Only the scalar tier binds there.

It passes the same tests as the asm tiers. `make PORTABLE=1 test` builds every test program against the portable
library and runs them all; three of them meet the missing assembly and say so instead of pretending:

- `test_k0` tests the assembly's own selftest kernels: with none, it prints that and checks nothing;
- `toks_abicheck_call` (the asm ABI checker that some tests route calls through) is a plain call;
- `test_tier` checks the wiring against the empty source list, so a stray `TOKS_HAVE_<KERNEL>` fails there too.

No test is skipped or loosened; the per-tier extra binaries (`test_bpe_<tier>`) do not exist because the tier does not.

Not covered: `libtoks_img` (`src/img`) has its own per-isa code and is built for arm64 and x86-64 only, by the
Makefile only.

Other isas were compiled, not run: the core and the tables pass `clang -fsyntax-only` for riscv64, powerpc64le and
loongarch64 linux targets (no sysroot here, so not the platform layer, and no machine to run them on). What ran is
arm64 and x86-64, where the portable build takes the same code path any other isa would: no cpu feature is consulted
on it.

## 2. cl and clang-cl

The C sources were written for clang, and used its spellings directly. What cl refuses, and what was done:

| construct | where it was | handled by |
|---|---|---|
| `__attribute__((always_inline))`, `__attribute__((noinline))` | kernels.h, k5_long.c, spm_c.c, stream.c | `TOKS_INLINE_ALWAYS`, `TOKS_NOINLINE` (`__forceinline`, `__declspec(noinline)`) |
| `__builtin_ctzll`, `__builtin_clzll` | norm.c, api.c, spm_c.c | `toks_ctz64`, `toks_clz64` (`_BitScanForward64`, `_BitScanReverse64`) |
| `__builtin_prefetch` | wp.c, unigram.c, spm_c.c | `toks_prefetch` (`_mm_prefetch`, `__prefetch`) |
| `__builtin_ia32_pause`, inline asm `yield` | par.c | `toks_cpu_relax` (`_mm_pause`, `__yield`) |
| `<stdatomic.h>`, `_Atomic` (cl: behind `/experimental:c11atomics`) | par.c, test_alloc.c | `src/par/atomic.h`: the Interlocked intrinsics on volatile words |
| a string literal of 1,147,417 bytes (cl: 65,535 at most, C1091) | src/gen/dict.c | integer initializers; the object's data is byte-identical |
| an empty initializer `{ }` (C23) | tests/c/test_primitives.inc | one unread `0u`, as the generator already wrote elsewhere |
| `__attribute__((visibility))` outside Windows | toks.h | only for gcc and clang |
| `#error` on any isa but arm64 and x86-64 | cpu.h | a generic isa with no feature bits |
| inline asm `cpuid` / `xgetbv` | cpu_detect.h | already had `__cpuidex` / `_xgetbv` under `_MSC_VER` |

Looked for and not found in `src/` or `tests/c` (by `clang -std=c11 -pedantic-errors`, `-Wvla`, and a search for
each): variable length arrays, statement expressions, computed goto, 128-bit integers, `typeof`, case ranges,
zero-length arrays, `restrict`, thread-local storage, nested functions. Used and supported by cl under `/std:c17`
(Visual Studio 2019 16.8 or later): `_Alignas`, `_Static_assert`, designated initializers, compound literals,
declarations after statements. The threads of `toks_par` were already Win32 (`CreateThread`, `WaitOnAddress`).

Two things cl does not have a switch for:

- **`-fno-strict-aliasing`**: cl does no type-based alias analysis, so there is nothing to turn off.
- **`-fwrapv`**: the Makefile builds with wrapping signed arithmetic. A build of the portable configuration
  without it, under clang's `-fsanitize=signed-integer-overflow,shift,pointer-overflow` with no recovery, ran every
  test program with no report: within what the tests execute, no signed overflow happens, so the flag changes
  nothing there. That is evidence, not a proof; a cl build that ever differs from clang's is a bug to report.

`TOKS_CC_ISO` (a definition a build may add) takes the ISO C spelling of everything in `compiler.h` whatever the
compiler is, so the fallback an unknown compiler gets is built and tested with a known one.

**What is verified, and where.**

| claim | verified by |
|---|---|
| cl compiles the tree and passes the tests, portable: x64 and arm64 (cl 19.52) | `portable.yml`: msvc-x64, msvc-arm64 |
| clang-cl does, portable and with the avx2 kernels (native and scalar) | `portable.yml`: clang-cl-x64-portable, clang-cl-x64-asm |
| cl's C with the kernels assembled by clang-cl passes the tests, native and scalar | `portable.yml`: msvc-x64-asm |
| clang-cl targeting arm64 compiles the library | `portable.yml`: clang-cl-arm64-build (built, not run) |
| the portable configuration is exact on linux x86-64 (`make PORTABLE=1 test`, clang 21.1.8; gcc and the ISO C fallback through CMake) | `portable.yml`: linux |
| the same on macOS arm64, with `make PORTABLE=1 test-guard` | a developer Mac and an M2 Ultra |
| gcc 13.3 on linux arm64 through CMake: portable and the ISO C fallback | a GB10, 45 of 45 tests each |
| x86-64 macOS (under Rosetta), macOS universal | a developer Mac; `test_load`'s address-space check fails under Rosetta, on master too |

Two notes from those runs. cl's first run found one error in the whole tree (a non-constant initializer in a test)
and three warnings; one warning is left, `test_breadth.c` adding an `int64_t` into a `long` counter. And gcc on
linux arm64 fails `test_k3_dsv3` in an **asm** build, on master as well: that test runs the C twin through the asm
ABI checker, which requires x18 untouched, and gcc on linux uses x18 as a scratch register. The ids are right; the
checker's rule is stricter than linux's ABI for C code. It does not arise in a portable build, which has no checker.

## 3. The asm kernels on Windows

**clang-cl: yes.** The `.S` files are GNU syntax with C preprocessing, and clang-cl is clang: `clang-cl /c k.S
/Fok.obj` assembles them as they stand. For every x86-64 kernel, the object clang-cl writes disassembles to the same
instructions and relocations as the one clang's GNU driver writes for `x86_64-pc-windows-msvc`, which is the build
`windows.yml` tests on every push (checked locally with llvm-objdump). So the avx2 tier with clang-cl is a build-system
matter only, and `CMakeLists.txt` does it (§4). One quirk: clang-cl leaves the preprocessed source as `<name>.asm`
in its working directory, so the build runs it in its own.

**cl: with clang-cl as the assembler.** cl has no assembler for these files, but it does not need one: the kernels
are COFF objects with the win64 calling convention and SEH unwind data, and the C side reaches them through two-pointer
calls and structs whose offsets `layout.h` pins with static assertions on both sides. `-DTOKS_ASM_COMPILER=clang-cl`
(CMake, x86-64) has clang-cl assemble `src/asm` while cl compiles everything else. It is opt-in: without it a cl
build is portable.

**Windows arm64: portable.** The neon kernels assemble for `aarch64-windows-msvc` (`make asmcheck` does it on every
test run), but they have never run on Windows arm64, so no build picks them by default.

**A MASM port (`ml64`, for a cl with no clang beside it): not done, and here is what it would take.** The x86-64 asm
is about 3,750 lines (`asm.h` 350, the K3 scanner 1,500, K6 980, K1 470, K5 400, K7 300, the selftest 110). Its
instructions are already Intel syntax (`.intel_syntax noprefix`), so most operand text would carry over. What would
not:

- the C preprocessor: every file includes `asm.h` and `layout.h` (the struct offsets and table constants the C code
  shares, about 170 preprocessor lines in the asm itself). `ml64` has no C preprocessor, so the constants would
  have to be generated into an include file, with a test that it matches `layout.h`;
- 39 GAS macros (`.macro` / `.endm`) and their callers, into MASM's macro language;
- the directive layer in `asm.h`: sections, alignment, symbol visibility, local labels, and the win64 unwind data
  (`.seh_*` into `PROC FRAME` / `.pushreg` / `.allocstack` / `.savexmm128` / `.endprolog`);
- rip-relative addressing (`[rip + SYM(x)]`), which MASM spells without the register.

A hand port would be a third copy of every kernel to keep exact, against this tree's own rule of two implementations
an isa and its line budget. The tractable version is a generator: preprocess each `.S`, translate the directive and
macro layer mechanically, and gate the result on its `.text` being byte-identical to clang's object (the comparison
used above for clang-cl). Until someone needs cl without clang-cl, `TOKS_ASM_COMPILER` covers the case. A Windows
arm64 port would be `armasm64`, a different syntax throughout, for kernels that have not run there.

## 4. CMakeLists.txt

The Makefile stays the build of record: `make test`, CI and the release use it. `CMakeLists.txt` at the root is the
reference for projects that vendor toks (`include/`, `src/`, `CMakeLists.txt`) and build with CMake:

```cmake
add_subdirectory(vendor/toks)
target_link_libraries(mylib PRIVATE toks::toks)
```

| option | meaning |
|---|---|
| `TOKS_PORTABLE` | `AUTO` (default), `ON`, `OFF` (the asm tier, or a configure error) |
| `TOKS_LIBRARY_TYPE` | `STATIC` (default; `SHARED` under `BUILD_SHARED_LIBS`), `SHARED`, `OBJECT` |
| `TOKS_BUILD_TESTS` | `tests/c` as executables in `<build>/tests` and as ctest tests; default on when toks is the top-level project |
| `TOKS_WARNINGS` | the Makefile's warning set as errors (cl: `/W3`, reported) |
| `TOKS_C_OPT` | the library's optimization flags; default `-O3` as the Makefile, `/O2` for cl and clang-cl |
| `TOKS_ASM_COMPILER` | cl only: a clang-cl to assemble the kernels with (§3) |

What `AUTO` builds, and why (the configure log's `toks <version>: ...` line names the rule that decided):

| target | compiler | built |
|---|---|---|
| linux or macOS, arm64 or x86-64 | gcc, clang | the asm tier, if a probe assembles every kernel with this toolchain; else portable |
| macOS universal (`CMAKE_OSX_ARCHITECTURES=arm64;x86_64`) | Apple clang | the asm tier of each slice: every kernel is wrapped so that only its own slice assembles it, and a generated header gives each slice its own `TOKS_HAVE_<KERNEL>` set |
| Windows x86-64 | clang, clang-cl, mingw gcc | the asm tier (clang-cl: one clang-cl command a kernel) |
| Windows x86-64 | cl | portable; the asm tier with `TOKS_ASM_COMPILER` |
| Windows arm64 | any | portable (`TOKS_PORTABLE=OFF` builds the neon kernels: untested there) |
| any other 64-bit little-endian isa (riscv64, ppc64le, loongarch64, ...) | any C11 compiler | portable |
| any other OS (the BSDs, Android, ...) | any | portable (`TOKS_PORTABLE=OFF` builds the asm tier: untested there) |
| 32-bit, or big-endian | any | not built (§1): no `toks` target in an embedding project (test `if (TARGET toks::toks)`), an error when toks is the top-level project |

Flags: the library gets the Makefile's semantic flags (`-O3 -fno-strict-aliasing -fwrapv -fno-builtin-strlen
-fno-builtin-bcmp`, hidden visibility, PIC, `-pthread` for `src/par` alone, the linux hardening flags), and for cl and
clang-cl `/std:c17 /O2` with the same `-f` flags passed to clang-cl through `/clang:`. With an `OBJECT` library and
clang-cl's asm objects, link the target (or add `$<TARGET_PROPERTY:toks,TOKS_ASM_OBJECTS>` beside
`$<TARGET_OBJECTS:toks>`): an object library does not carry objects it did not compile.

**Keeping the two builds in step.** `make cmake-sync` (`tools/ci/cmake_sync.py`) compares them: for the asm tier of
the host and for the portable configuration, the compile command of every library source from `make -n -B lib` against
CMake's `compile_commands.json`. They must name the same sources, and each source the same flags as a set. A flag
added to one build and not the other fails it; a new source file is picked up by both (both glob the directories).
`portable.yml` runs it on every change to either file. The tests' flags and the per-compiler branches for cl and
clang-cl have no Makefile counterpart and are checked by running them.

Checked locally with CMake 4.3 on macOS arm64: the asm tier (46 tests), portable (45), universal (both slices: the
arm64 slice natively binding neon, the x86-64 slice under Rosetta binding avx2), gcc 15.2 (asm and portable), and
`add_subdirectory` from another project as `STATIC`, `SHARED` and `OBJECT`. The clang-cl path was configured for a
Windows target and its kernel objects built; nothing of it was linked or run here.

## 5. Speed

The portable configuration is the scalar tier, so its cost is the asm tier's margin over the C twins, which the
release tables already measure on the benchmark machines: across 88 cells a machine the asm tier is a median 2.14x
faster cold on gb10c (neon) and 2.63x on tr9970x (avx2), and never slower (README, docs/bench/e2e.md).

`tools/bench/portable.sh` measures the portable **build** against the asm build directly: `tools/bench/e2e.c`'s
cells for both libraries on the same chunks, asm, portable, portable, asm a cell, with the ids of both checked
against each other and against hf tokenizers 0.23.2 outside the timers.

Measured on an Apple M2 Ultra (the `m2ultra` class of docs/machines.md; macOS 26.5, Apple clang 21.0.0), library at
commit `5e5cc5c`, one thread, unpinned (macOS has no pin), the pinned corpus whole. The box was otherwise idle: before
and after the run its busiest process other than the window server used under 3% of a core; the 1-minute load
during the run was 1.4 to 8.7, median 1.8, the run's own builds and reference passes included. It is e2e.sh's kind of
run (best of 5, no intervals): a quick look, not a certified cell.

```sh
TOKS_HOST_KEY=m2ultra CORPORA="en code ml cjk" tools/bench/portable.sh
```

Raw log: `docs/bench/raw/portable-m2ultra-5e5cc5c.log`. 40 cells (gpt2, llama3, o200k, qwen38, gemma4; en, code,
ml, cjk; 4 KiB chunks and whole-corpus calls), all 40 exact: the asm build's ids, the portable build's and hf's are
one sha-256 a cell.

| state | asm tier (neon) over portable: min / median / max | portable build, MB/s: min / median / max |
|---|---|---|
| cold (first sight) | 1.03x / 2.14x / 4.40x | 58 / 98 / 202 |
| pass (after other text) | 1.00x / 2.32x / 4.07x | 73 / 99 / 191 |
| warm (the same text again) | 0.95x / 2.71x / 6.82x | 75 / 216 / 17,668 |

Cold, 4 KiB chunks, portable / asm MB/s (ratio):

| tokenizer | en | code | ml | cjk |
|---|---|---|---|---|
| gpt2 | 96 / 282 (2.93x) | 90 / 306 (3.39x) | 64 / 126 (1.99x) | 91 / 129 (1.43x) |
| llama3 | 95 / 276 (2.91x) | 106 / 373 (3.50x) | 58 / 120 (2.05x) | 88 / 154 (1.75x) |
| o200k | 96 / 292 (3.04x) | 110 / 430 (3.93x) | 63 / 122 (1.93x) | 99 / 166 (1.67x) |
| qwen38 | 99 / 283 (2.86x) | 104 / 354 (3.42x) | 62 / 119 (1.93x) | 88 / 151 (1.71x) |
| gemma4 | 134 / 157 (1.17x) | 118 / 121 (1.03x) | 83 / 100 (1.20x) | 153 / 203 (1.32x) |

Reading it: cold, the byte-level BPE tokenizers lose about 3.5x on English and 3.8x on code without the kernels,
about 2.1x on the multilingual text and about 1.7x on CJK (medians over both chunk sizes); gemma4
(SentencePiece-style, where less of the time is in a kernel) loses 1.0x to 1.5x. Warm is the replay of text the
scratch has seen, where the memo answers and what is left is mostly scanning: there the neon kernels are up to 6.8x
faster on 4 KiB English (10.3 GB/s against 1.6 GB/s for llama3).

The same command run a second time on the same box gave the same medians (2.15x, 2.32x, 2.71x). A run on a busy
developer Mac (Apple M5 Max, a subset of the corpus, 30 cells, all exact) gave 2.02x cold and 2.41x pass. On that
machine the portable build and the asm build forced to `TOKS_TIER=scalar` measured the same, as they should: they are
the same code (llama3, en, 4 KiB: cold 136 and 143 MB/s against 142 and 140).

So an engine that falls back to the portable configuration keeps exact ids at roughly half the speed of the asm
tier on first sight: about 60 to 200 MB/s on one M2 Ultra core.

## 6. CI

`.github/workflows/portable.yml`, on GitHub-hosted runners (reported, not required):

| job | builds | runs |
|---|---|---|
| msvc-x64, msvc-arm64 | CMake, cl, portable | the whole suite through `tools\win\test.cmd` (`TOKS_TESTS_DIR`), then `tools/ci/suites.py` |
| clang-cl-x64-portable | CMake, clang-cl, `TOKS_PORTABLE=ON` | the same |
| clang-cl-x64-asm | CMake, clang-cl, the avx2 kernels | the same, native and `TOKS_TIER=scalar` |
| msvc-x64-asm | CMake, cl, the kernels by clang-cl | the same, native and scalar |
| clang-cl-arm64-build | CMake, clang-cl targeting arm64 | the library builds; nothing runs |
| linux | `make PORTABLE=1 test`; `make cmake-sync`; CMake with gcc; CMake with `TOKS_CC_ISO` | the whole suite each time |

Each Windows job fails if CMake chose another configuration than the job is for (cl must come out portable; the asm
jobs must not fall back). cl's warnings are counted in the log, not gated.

## 7. The Windows release build

The release artifacts for Windows x86-64 (docs/release.md) are not built by CMake or by cl. They come from
`tools\win\build.cmd`: clang 21.1.8's GNU driver for `x86_64-pc-windows-msvc`, the Makefile's flags, the avx2
kernels, Visual Studio's linker and SDK. `windows.yml` builds and tests exactly that on every push.

| what | where it comes from | checked by |
|---|---|---|
| `libtoks.lib`, `toks.dll` + `toks.lib` | build.cmd | `tools\win\test.cmd`: every tests/c program, test_e2e against the dll |
| `libtoks_img.lib`, `toks_img.dll` + `toks_img.lib` | build.cmd (src/img: the Makefile's flags; CMake does not build it) | test.cmd: `test_img` (guard pages by VirtualProtect, threads by CreateThread) and `test_png_fast`; `tests/img/jpeg_fixtures.py` through the dll |
| `toks-<v>-windows-x86_64.zip` | `tools/release.sh` under Git Bash | `tools\win\consumer.cmd`: a program against the unpacked zip with clang and cl, static and dll, `/MT` and `/MD` |
| `libtoks-<v>-cp3XX-cp3XX-win_amd64.whl` | `python/setup.py` (`build.cmd lib`, then clang links the module) | python/tests through the installed wheel; `tools/win/imports.py` |

What libtoks_img needed there:

- **The source was already written for both.** File reads (`CreateFileA` / `GetFileSizeEx` / `ReadFile` in place of
  open / fstat / read), the environment (`GetEnvironmentVariableA`), the C-locale number parser (`_strtod_l`) and
  the libwebp binding (`LoadLibraryExA` / `GetProcAddress` in place of dlopen / dlsym) had their `_WIN32` branches;
  they had never been compiled. They compile clean under the library's `-Wall -Wextra -Wconversion -Werror`.
- **One real bug, in portable C.** `pinf.c`'s table builder called `make_entry(sym_res(kind, s, &ex), l, ex)`: C does
  not order a call's arguments, and clang evaluates them right to left for the Microsoft ABI, so `ex` was read before
  `sym_res` wrote it. Every Huffman table carried garbage extra-bit counts, the fast inflater refused valid streams,
  and PNG decoding fell back to the exact path: right pixels, the slow way. `test_png_fast`'s direct pinf checks
  caught it on the first Windows run (2,596 of 53,809 checks); gcc on linux x86-64, which also evaluates right to
  left, reproduces it. `sym_res` now has its own statement.
- **clang's builtins.** `sniff.c` divides a 128-bit integer (`__udivti3`) and `__builtin_cpu_supports` reads
  `__cpu_model` / `__cpu_features2`. On linux and macOS the compiler's runtime library is on every link line; link.exe
  has none. build.cmd puts clang's static builtins library (`clang_rt.builtins-x86_64.lib`, from its resource
  directory) into `libtoks_img.lib` whole and on `toks_img.dll`'s link line, so no consumer needs anything of
  clang's. A link takes the two objects it uses. libtoks itself calls no builtin.
- **WebP.** As on linux and macOS, libwebp is bound at load if one is found (`libwebp-7.dll`, then `webp.dll`) and a
  WebP input without it is `TOKS_IMG_E_NOCODEC`. The search is `LOAD_LIBRARY_SEARCH_DEFAULT_DIRS`: the program's
  directory, System32 and directories added with `AddDllDirectory` (Python's `os.add_dll_directory`), never the
  current directory or `PATH`. No WebP image has been decoded on Windows: CI has no libwebp dll, so what is tested
  there is the binding finding none.
- **Paths.** The C libraries open paths with the `A` functions, that is in the ANSI code page. The Python binding
  encodes a `str` path to that code page (`PyUnicode_AsMBCSString`), so any path the code page can spell loads
  (python/tests' `test_non_ascii_path`); one it cannot raises `UnicodeEncodeError`. A C caller passes ANSI bytes. UTF-8
  paths through the `W` functions would be a change to `src/platform/file.c` and `src/img/config.c`.

The C runtime: build.cmd's objects name none (clang's GNU driver embeds no default library), so `libtoks.lib` and
`libtoks_img.lib` link under `/MT` and `/MD`; the dlls and the wheel's `.pyd` files are linked against the static
runtime (`libcmt`), so they import `KERNEL32.dll` (toks.dll also `api-ms-win-core-synch-l1-2-0.dll`, WaitOnAddress;
a `.pyd` also its `python3XX.dll`) and nothing a stock Windows lacks.

Not built for Windows: arm64 (no bundle, no wheel; §3), and libtoks_img outside build.cmd (CMake still builds
libtoks alone).
