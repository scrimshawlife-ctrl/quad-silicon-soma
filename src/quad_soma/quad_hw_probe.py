#!/usr/bin/env python3
"""Cross-platform 4-silicon hardware telemetry probe for Quad-Silicon Soma HUD.

Supports both Windows and Linux with zero external Python dependencies:
- **Linux (`sys.platform == "linux"`):**
  * CPU utilization from `/proc/stat` delta
  * Discrete NVIDIA GPU utilization & VRAM from `nvidia-smi` (if installed)
  * AMD Radeon iGPU utilization from `/sys/class/drm/card*/device/gpu_busy_percent`
  * AMD XDNA2 NPU presence/telemetry from `/sys/class/accel/accel*` (amdxdna)
- **Windows (`sys.platform == "win32"`):**
  * RTX GPU via `nvidia-smi`
  * AMD Radeon iGPU, AMD XDNA2 NPU, and CPU via persistent PowerShell CIM loop

Serves cached JSON on `http://127.0.0.1:52626/hw` (`--host`, `--port`). Loopback-only, stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

STATE_LOCK = threading.Lock()
STATE: dict[str, Any] = {
    "ok": False,
    "ts": 0.0,
    "rtx_util_pct": 0.0,
    "rtx_vram_used_mib": 0,
    "rtx_vram_total_mib": 0,
    "igpu_util_pct": 0.0,
    "npu_util_pct": 0.0,
    "cpu_util_pct": 0.0,
    "luid_map": {},
    "engine": "py-linux-sysfs" if sys.platform == "linux" else "py-win-cim",
    "poll_ms": 0.0,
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


def read_linux_cpu_times(proc_stat: Path = Path("/proc/stat")) -> tuple[int, int] | None:
    """Return `(idle, total)` jiffies from Linux `/proc/stat`."""
    try:
        first = proc_stat.read_text(encoding="utf-8").splitlines()[0]
        parts = [int(x) for x in first.split()[1:]]
        idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
        return idle, sum(parts)
    except Exception:
        return None


def read_linux_amd_igpu_util(drm_root: Path = Path("/sys/class/drm")) -> tuple[float, str]:
    """Read AMD Radeon iGPU `gpu_busy_percent` from Linux DRM sysfs (vendor `0x1002`)."""
    try:
        for card in sorted(drm_root.glob("card[0-9]*")):
            dev = card / "device"
            vendor_p = dev / "vendor"
            busy_p = dev / "gpu_busy_percent"
            if not (vendor_p.exists() and busy_p.exists()):
                continue
            vendor = vendor_p.read_text(encoding="utf-8").strip().lower()
            if vendor == "0x1002":
                val = float(busy_p.read_text(encoding="utf-8").strip())
                return round(max(0.0, min(100.0, val)), 1), card.name
    except Exception:
        pass
    return 0.0, ""


def read_linux_xdna_npu_util(accel_root: Path = Path("/sys/class/accel")) -> tuple[float, str]:
    """Read AMD XDNA2 NPU busy% (or detect `accel*` device) from Linux sysfs."""
    try:
        for dev in sorted(accel_root.glob("accel*")):
            for cand in ("device/busy_percent", "device/npu_busy_percent", "device/utilization"):
                p = dev / cand
                if p.exists():
                    val = float(p.read_text(encoding="utf-8").strip())
                    return round(max(0.0, min(100.0, val)), 1), dev.name
            return 0.0, dev.name
    except Exception:
        pass
    return 0.0, ""


def poll_linux_snapshot(
    prev_cpu: tuple[int, int] | None = None,
    *,
    proc_stat: Path = Path("/proc/stat"),
    drm_root: Path = Path("/sys/class/drm"),
    accel_root: Path = Path("/sys/class/accel"),
) -> tuple[dict[str, Any], tuple[int, int] | None]:
    """Take one non-blocking Linux hardware snapshot (CPU + AMD DRM + XDNA accel)."""
    t0 = time.perf_counter()
    cur_cpu = read_linux_cpu_times(proc_stat)
    cpu_pct = 0.0
    if prev_cpu is not None and cur_cpu is not None:
        d_idle = cur_cpu[0] - prev_cpu[0]
        d_total = cur_cpu[1] - prev_cpu[1]
        if d_total > 0:
            cpu_pct = round(max(0.0, min(100.0, 100.0 * (1.0 - d_idle / d_total))), 1)
    igpu_pct, igpu_id = read_linux_amd_igpu_util(drm_root)
    npu_pct, npu_id = read_linux_xdna_npu_util(accel_root)
    poll_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return (
        {
            "ok": True,
            "ts": time.time(),
            "cpu_util_pct": cpu_pct,
            "igpu_util_pct": igpu_pct,
            "npu_util_pct": npu_pct,
            "luid_map": {
                "rtx": "nvidia-smi" if STATE.get("rtx_vram_total_mib") else "",
                "igpu": igpu_id,
                "npu": npu_id,
            },
            "engine": "py-linux-sysfs",
            "poll_ms": poll_ms,
        },
        cur_cpu,
    )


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
                    if not STATE.get("ok"):
                        STATE["ok"] = True
                        STATE["ts"] = time.time()
        except Exception:
            pass
        time.sleep(1.0)


def _linux_loop() -> None:
    prev = read_linux_cpu_times()
    while True:
        time.sleep(1.0)
        snap, prev = poll_linux_snapshot(prev)
        with STATE_LOCK:
            STATE.update(snap)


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
                            "engine": "py-win-cim",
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cross-platform Quad-Silicon hardware telemetry probe")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("QUAD_HW_PROBE_PORT", "52626")))
    args = ap.parse_args(argv)

    threading.Thread(target=_nvsmi_loop, daemon=True).start()
    if sys.platform == "win32":
        threading.Thread(target=_cim_loop, daemon=True).start()
    else:
        snap, _ = poll_linux_snapshot(None)
        with STATE_LOCK:
            STATE.update(snap)
        threading.Thread(target=_linux_loop, daemon=True).start()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(
        f"quad_hw_probe ({STATE['engine']}) listening on http://{args.host}:{args.port}/hw",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
