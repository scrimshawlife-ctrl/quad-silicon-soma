#Requires -Version 7.0
# Read-only Windows host checks. This script never starts or stops a model service.
[CmdletBinding(DefaultParameterSetName='Watch')]
param(
    [Parameter(Mandatory,ParameterSetName='Preflight')][switch]$Preflight,
    [Parameter(Mandatory,ParameterSetName='Watch')][int]$FlmPid,
    [Parameter(Mandatory,ParameterSetName='Watch')][int]$LlamaPid,
    [Parameter(Mandatory,ParameterSetName='Watch')][string]$HealthFile,
    [Parameter(Mandatory,ParameterSetName='Watch')][string]$SamplesFile
)
$ErrorActionPreference = 'Stop'
if (-not $IsWindows) { throw 'This example requires Windows, PowerShell 7 and nvidia-smi.' }
$boot = (Get-CimInstance Win32_OperatingSystem).LastBootUpTime
$start = $boot.ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ss.fffZ")
$query = "*[System[TimeCreated[@SystemTime >= '$start'] and (" +
    "Provider[@Name='Microsoft-Windows-WHEA-Logger'] or (EventID=4101 and Provider[@Name='Display']) or " +
    "(EventID=2004 and Provider[@Name='Microsoft-Windows-Resource-Exhaustion-Detector']) or " +
    "(EventID=1001 and Provider[@Name='Microsoft-Windows-WER-SystemErrorReporting']) or " +
    "(EventID=37 and Provider[@Name='Microsoft-Windows-Kernel-Processor-Power']) or " +
    "(EventID=14 and Provider[@Name='nvlddmkm']))]]"

function Get-PilotHostSample {
    $issues = [Collections.Generic.List[string]]::new()
    $os = Get-CimInstance Win32_OperatingSystem
    if ($os.LastBootUpTime -ne $boot) { $issues.Add('boot changed') }
    $filter = [System.Diagnostics.Eventing.Reader.EventLogQuery]::new(
        'System', [System.Diagnostics.Eventing.Reader.PathType]::LogName, $query)
    $reader = [System.Diagnostics.Eventing.Reader.EventLogReader]::new($filter)
    try {
        $eventRecord = $reader.ReadEvent()
        if ($null -ne $eventRecord) {
            $issues.Add("$($eventRecord.ProviderName) event $($eventRecord.Id) since boot")
            $eventRecord.Dispose()
        }
    } finally { $reader.Dispose() }
    foreach ($name in 'flm','llama-server') {
        $found = @(Get-Process -Name $name -ErrorAction SilentlyContinue)
        $expected = if ($name -eq 'flm') { $FlmPid } else { $LlamaPid }
        if ($Preflight) {
            if ($found.Count) { $issues.Add("$name already running") }
        } elseif ($found.Count -ne 1 -or $found[0].Id -ne $expected) {
            $issues.Add("unexpected or missing $name process")
        }
    }
    $available = [int]($os.FreePhysicalMemory / 1024)
    $nv = @(nvidia-smi --query-gpu=temperature.gpu,memory.free --format=csv,noheader,nounits)
    if ($LASTEXITCODE -ne 0 -or $nv.Count -ne 1) { throw 'Expected one NVIDIA adapter.' }
    $values = $nv[0].Split(',')
    $temp = [double]::Parse($values[0], [Globalization.CultureInfo]::InvariantCulture)
    $free = [int]$values[1]
    if ($available -lt 3072 -or $temp -gt 80 -or $free -lt 500) { $issues.Add('resource threshold exceeded') }
    if ($issues.Count) { throw ($issues -join ', ') }
    "$([DateTime]::UtcNow.ToString('o')),$available,$temp,$free"
}

if ($Preflight) {
    Get-PilotHostSample
    return
}
$signal = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($HealthFile)
$log = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($SamplesFile)
if ($signal -eq $log -or "$signal.new" -eq $log) { throw 'Use separate files.' }
foreach ($file in $signal,"$signal.new",$log) {
    if (Test-Path -LiteralPath $file) { throw 'Use fresh heartbeat and sample paths.' }
}
try {
    $timer = [Diagnostics.Stopwatch]::StartNew()
    while ($true) {
        $sample = Get-PilotHostSample
        Add-Content -LiteralPath $log -Value $sample
        if ($timer.Elapsed.TotalSeconds -ge 12) { throw 'Missed heartbeat interval' }
        [IO.File]::WriteAllText("$signal.new",'OK')
        [IO.File]::Move("$signal.new",$signal,$true)
        $timer.Restart()
        Start-Sleep -Seconds 2
    }
} finally {
    [IO.File]::WriteAllText($signal,'STOP')
}
