# ============================================================================
# OpenMOR Windows Build Script (build.ps1)
# ----------------------------------------------------------------------------
# Compiles all C++20 source files in src\ into build\openmor.exe using the
# bundled MinGW-w64 g++ toolchain. Pass `-Static:$false` to link runtime DLLs
# dynamically instead of producing a self-contained executable.
# ============================================================================

param(
    # Default to static linking so openmor.exe runs standalone without MinGW DLLs.
    [switch]$Static = $true
)

# Halt immediately on PowerShell cmdlet errors (native exe exit codes are checked below).
$ErrorActionPreference = 'Stop'

# Resolve project root relative to this script's location, independent of caller cwd.
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

# Locate the bundled MinGW-w64 C++ compiler and fail fast if it is missing.
$gpp = Join-Path $root 'tools\mingw\mingw64\bin\g++.exe'
if (-not (Test-Path $gpp)) { throw "g++ not found at $gpp" }

# Ensure the build output directory exists; suppress directory creation output.
New-Item -ItemType Directory -Force -Path (Join-Path $root 'build') | Out-Null

# Gather every .cpp translation unit under src\ for a single-step compile and link.
$sources = Get-ChildItem (Join-Path $root 'src') -Filter '*.cpp' | ForEach-Object { $_.FullName }
$out = Join-Path $root 'build\openmor.exe'

# Stage the freshly linked executable under %TEMP% with a unique GUID filename before
# moving it over build\openmor.exe. On Windows this avoids link failures when Defender
# real-time scanning or a recently exited process briefly locks the target path, and
# prevents leaving behind a partial/corrupt executable if compilation fails.
$stageOut = Join-Path $env:TEMP ("openmor_build_" + [guid]::NewGuid().ToString("N") + ".exe")

# Compiler optimization, architecture, diagnostics, and release flags:
#   -std=c++20    : enables C++20 features used by the engine (e.g. std::bit_cast).
#   -O3           : aggressive optimization for maximum search/eval throughput.
#   -march=native : targets this machine's CPU features (e.g. AVX2 paths in nnue.cpp).
#   -Wall -Wextra : broad warning coverage for common mistakes.
#   -Wshadow      : catches accidental variable shadowing across nested scopes.
#   -DNDEBUG      : compiles out debug assertions for release performance.
$flags = @('-std=c++20', '-O3', '-march=native', '-Wall', '-Wextra', '-Wshadow', '-DNDEBUG')
if ($Static) {
    # Embed GCC, libstdc++, and POSIX threading support statically so the binary
    # does not depend on external MinGW DLLs at runtime.
    $flags += @('-static', '-static-libgcc', '-static-libstdc++', '-pthread')
}

Write-Output "Compiling OpenMOR -> $out"
# Splat flag and source arrays so each element is passed as a distinct argument to g++.
& $gpp @flags @sources -o $stageOut

# PowerShell 5.1 does not throw automatically on non-zero native command exit codes.
if ($LASTEXITCODE -ne 0) { throw "Compilation failed!" }

# Atomically/cleanly replace build\openmor.exe once linking has fully succeeded.
Move-Item -Force $stageOut $out
Write-Output "Build succeeded."
