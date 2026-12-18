param(
    [switch]$Static = $true
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$gpp = Join-Path $root 'tools\mingw\mingw64\bin\g++.exe'
if (-not (Test-Path $gpp)) { throw "g++ not found at $gpp" }

New-Item -ItemType Directory -Force -Path (Join-Path $root 'build') | Out-Null
$sources = Get-ChildItem (Join-Path $root 'src') -Filter '*.cpp' | ForEach-Object { $_.FullName }
$out = Join-Path $root 'build\openmor.exe'
$stageOut = Join-Path $env:TEMP ("openmor_build_" + [guid]::NewGuid().ToString("N") + ".exe")

$flags = @('-std=c++20', '-O3', '-march=native', '-Wall', '-Wextra', '-Wshadow', '-DNDEBUG')
if ($Static) {
    $flags += @('-static', '-static-libgcc', '-static-libstdc++', '-pthread')
}

Write-Output "Compiling OpenMOR -> $out"
& $gpp @flags @sources -o $stageOut
if ($LASTEXITCODE -ne 0) { throw "Compilation failed!" }
Move-Item -Force $stageOut $out
Write-Output "Build succeeded."
