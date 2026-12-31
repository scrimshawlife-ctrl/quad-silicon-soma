$ErrorActionPreference = 'Stop'
$Dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Src = Join-Path $Dir 'quad_hw_probe.c'
$Out = Join-Path $Dir 'quad_hw_probe.exe'

$Clang = (Get-Command clang.exe -ErrorAction SilentlyContinue).Source
if (-not $Clang) {
  $Candidate = Join-Path $env:ProgramFiles 'LLVM\bin\clang.exe'
  if (Test-Path $Candidate) { $Clang = $Candidate }
}
if (-not $Clang) { throw 'clang.exe not found in PATH or Program Files\LLVM\bin' }

$Vcvars = $env:VCVARS64
if (-not $Vcvars -and (Get-Command vswhere.exe -ErrorAction SilentlyContinue)) {
  $VsPath = & vswhere.exe -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
  if ($VsPath) {
    $C = Join-Path $VsPath 'VC\Auxiliary\Build\vcvars64.bat'
    if (Test-Path $C) { $Vcvars = $C }
  }
}

$Flags = '-O2 -std=c11'
$Libs = '-lpdh -lws2_32'
if ($Vcvars -and (Test-Path $Vcvars)) {
  $Cmd = "call `"$Vcvars`" >nul && `"$Clang`" $Flags -o `"$Out`" `"$Src`" $Libs"
  cmd.exe /c $Cmd
} else {
  & $Clang -O2 -std=c11 -o $Out $Src -lpdh -lws2_32
}
if ($LASTEXITCODE -ne 0) { throw "clang build failed with exit code $LASTEXITCODE" }
Write-Output "Built: $Out"
