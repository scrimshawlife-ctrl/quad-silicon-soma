$ErrorActionPreference = 'Stop'
$Dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Src = Join-Path $Dir 'neuralsplice_avx512.c'
$Out = Join-Path $Dir 'neuralsplice_avx512.dll'

# Discover clang.exe from PATH or standard LLVM install location.
$Clang = (Get-Command clang.exe -ErrorAction SilentlyContinue).Source
if (-not $Clang) {
  $Candidate = Join-Path $env:ProgramFiles 'LLVM\bin\clang.exe'
  if (Test-Path $Candidate) { $Clang = $Candidate }
}
if (-not $Clang) { throw 'clang.exe not found in PATH or Program Files\LLVM\bin' }

# Optionally import MSVC/WinSDK environment via VCVARS64 env var or vswhere.
$Vcvars = $env:VCVARS64
if (-not $Vcvars -and (Get-Command vswhere.exe -ErrorAction SilentlyContinue)) {
  $VsPath = & vswhere.exe -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  if ($VsPath) {
    $C = Join-Path $VsPath 'VC\Auxiliary\Build\vcvars64.bat'
    if (Test-Path $C) { $Vcvars = $C }
  }
}

$Flags = '-O3 -march=znver5 -mavx512f -mavx512bf16 -mavx512vnni -mavx512bw -fno-math-errno -funroll-loops -std=c11 -shared'
if ($Vcvars -and (Test-Path $Vcvars)) {
  $Cmd = "call `"$Vcvars`" >nul && `"$Clang`" $Flags -o `"$Out`" `"$Src`""
  cmd.exe /c $Cmd
} else {
  & $Clang -O3 -march=znver5 -mavx512f -mavx512bf16 -mavx512vnni -mavx512bw -fno-math-errno -funroll-loops -std=c11 -shared -o $Out $Src
}
if ($LASTEXITCODE -ne 0) { throw "clang build failed with exit code $LASTEXITCODE" }
Write-Output "Built: $Out"
