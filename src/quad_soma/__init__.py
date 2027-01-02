"""Quad-Silicon Soma components (System 1 NPU subconscious, tool guard, telemetry HUD)."""

__version__ = "2.0.0"

from .npu_subconscious import (
    ImmuneScanResult,
    NpuSubconsciousConfig,
    QuadTelemetryBuffer,
    VerifyResult,
    annotate_tainted_tool_messages,
    clear_immune_cache,
    constraint_severity,
    filter_npu_forbidden_tool_calls,
    load_npu_subconscious_config,
    scan_tool_outputs_for_injection,
    verify_response_constraints,
)

__all__ = [
    "ImmuneScanResult",
    "NpuSubconsciousConfig",
    "QuadTelemetryBuffer",
    "VerifyResult",
    "annotate_tainted_tool_messages",
    "clear_immune_cache",
    "constraint_severity",
    "filter_npu_forbidden_tool_calls",
    "load_npu_subconscious_config",
    "scan_tool_outputs_for_injection",
    "verify_response_constraints",
]
