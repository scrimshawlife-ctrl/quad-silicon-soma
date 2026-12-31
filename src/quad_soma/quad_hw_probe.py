#!/usr/bin/env python3
"""Lightweight Windows hardware telemetry probe for Quad-Silicon Soma HUD.

Runs a single persistent PowerShell loop reading Windows CIM perf counters:
- RTX 5060 Ti: nvidia-smi (authoritative util + VRAM MiB)
- AMD Radeon 8060S: LUID with 3D + Compute + Video (without OFA_0)
- AMD XDNA2 NPU: Compute-only LUID (on EVO-X3: luid_0x00000000_0x00017C68)
- Zen 5 CPU: Win32_PerfFormattedData_PerfOS_Processor (_Total)

Serves cached JSON on http://127.0.0.1:52626/hw. Loopback-only, stdlib only.
"""

from __future__ import annotations

import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE_LOCK = threading.Lock()
STATE: dict = {
    "ok": False,
    "ts": 0.0,
    "rtx_util_pct": 0.0,
    "rtx_vram_used_mib": 0,
    "rtx_vram_total_mib": 0,
    "igpu_util_pct": 0.0,
    "npu_util_pct": 0.0,
    "cpu_util_pct": 0.0,
    "luid_map": {},
}

PS_STREAM_SCRIPT = r"""
$ErrorActionPreference = 'SilentlyContinue'
$luidTypes = @{}
$init = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine
foreach ($row in $init) {
  if ($row.Name -match '(luid_0x[0-9a-f]+_0x[0-9a-f]+).*engtype_([a-z0-9_]+)') {
    $l = $Matches[1].ToLower()
    $e = $Matches[2].ToLower()
    if (-not $luidTypes.ContainsKey($l)) { $luidTypes[$l] = @{} }
    $luidTypes[$l][$e] = $true
  }
}
$rtxLuid = ''
$igpuLuid = ''
$npuLuid = ''
foreach ($l in $luidTypes.Keys) {
  $ts = $luidTypes[$l]
  if ($ts.ContainsKey('ofa_0') -or $ts.ContainsKey('vr')) { $rtxLuid = $l }
  elseif ($ts.ContainsKey('compute') -and $ts.ContainsKey('3d') -and $ts.ContainsKey('video')) { $igpuLuid = $l }
  elseif ($ts.Count -eq 1 -and $ts.ContainsKey('compute')) { $npuLuid = $l }
}
while ($true) {
  $cpu = 0.0
  $proc = Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'"
  if ($proc) { $cpu = [double]$proc.PercentProcessorTime }
  $rows = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine
  $igpu = 0.0
  $npu = 0.0
  $rtxPdh = 0.0
  foreach ($r in $rows) {
    $u = [double]$r.UtilizationPercentage
    if ($u -le 0) { continue }
    if ($r.Name -match '(luid_0x[0-9a-f]+_0x[0-9a-f]+).*engtype_([a-z0-9_]+)') {
      $l = $Matches[1].ToLower()
      if ($l -eq $npuLuid) { $npu += $u }
      elseif ($l -eq $igpuLuid) { if ($u -gt $igpu) { $igpu = $u } }
      elseif ($l -eq $rtxLuid) { if ($u -gt $rtxPdh) { $rtxPdh = $u } }
    }
  }
  if ($npu -gt 100) { $npu = 100 }
  if ($igpu -gt 100) { $igpu = 100 }
  if ($rtxPdh -gt 100) { $rtxPdh = 100 }
  $obj = @{
    cpu = [math]::Round($cpu, 1)
    igpu = [math]::Round($igpu, 1)
    npu = [math]::Round($npu, 1)
    rtx_pdh = [math]::Round($rtxPdh, 1)
    rtx_luid = $rtxLuid
    igpu_luid = $igpuLuid
    npu_luid = $npuLuid
  }
  [Console]::Out.WriteLine(($obj | ConvertTo-Json -Compress))
  [Console]::Out.Flush()
  Start-Sleep -Milliseconds 1000
}
"""


def _nvsmi_loop() -> None:
    while True:
        try:
            r = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=4,
                stdin=subprocess.DEVNULL,
            )
            if r.returncode == 0 and r.stdout.strip():
                parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
                with STATE_LOCK:
                    STATE["rtx_util_pct"] = round(float(parts[0]), 1)
                    STATE["rtx_vram_used_mib"] = int(parts[1])
                    STATE["rtx_vram_total_mib"] = int(parts[2])
        except Exception:
            pass
        time.sleep(1.0)


def _cim_loop() -> None:
    while True:
        proc = None
        try:
            proc = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", PS_STREAM_SCRIPT],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                doc = json.loads(line)
                with STATE_LOCK:
                    STATE.update(
                        {
                            "ok": True,
                            "ts": time.time(),
                            "cpu_util_pct": float(doc.get("cpu") or 0.0),
                            "igpu_util_pct": float(doc.get("igpu") or 0.0),
                            "npu_util_pct": float(doc.get("npu") or 0.0),
                            "luid_map": {
                                "rtx": doc.get("rtx_luid") or "",
                                "igpu": doc.get("igpu_luid") or "",
                                "npu": doc.get("npu_luid") or "",
                            },
                        }
                    )
        except Exception:
            pass
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
        time.sleep(2.0)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, _fmt: str, *_args: object) -> None:
        return

    def do_GET(self) -> None:
        if self.path.split("?")[0] not in ("/hw", "/health"):
            self.send_response(404)
            self.end_headers()
            return
        with STATE_LOCK:
            body = json.dumps(STATE).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)


def main() -> int:
    threading.Thread(target=_nvsmi_loop, daemon=True).start()
    threading.Thread(target=_cim_loop, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", 52626), Handler)
    srv.daemon_threads = True
    print("quad_hw_probe v2 listening on http://127.0.0.1:52626/hw", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
