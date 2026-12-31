#!/usr/bin/env bash
set -euo pipefail

# Portable Linux -> Windows x86_64-pc-windows-msvc cross-build for quad-soma-rs.
# Requires:
#   MSVC_LIB_DIR    path to MSVC VC\Tools\MSVC\<ver>\lib\x64
#   WINSDK_UCRT_DIR path to Windows Kits\10\Lib\<ver>\ucrt\x64
#   WINSDK_UM_DIR   path to Windows Kits\10\Lib\<ver>\um\x64

if [[ -z "${MSVC_LIB_DIR:-}" || -z "${WINSDK_UCRT_DIR:-}" || -z "${WINSDK_UM_DIR:-}" ]]; then
  echo "Usage: MSVC_LIB_DIR=... WINSDK_UCRT_DIR=... WINSDK_UM_DIR=... $0" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SYSROOT="$(rustc --print sysroot)"
HOST_TRIPLE="$(rustc -vV | awk '/^host:/{print $2}')"

RUST_LLD="$(find "$SYSROOT/lib/rustlib/$HOST_TRIPLE/bin" -maxdepth 2 -name 'rust-lld' 2>/dev/null | head -n1 || true)"
if [[ -z "$RUST_LLD" ]]; then
  echo "rust-lld not found under $SYSROOT/lib/rustlib/$HOST_TRIPLE/bin" >&2
  exit 1
fi

WRAPPER="$(mktemp "${TMPDIR:-/tmp}/rust-lld-link.XXXXXX.sh")"
trap 'rm -f "$WRAPPER"' EXIT
cat > "$WRAPPER" <<EOF
#!/usr/bin/env bash
exec "$RUST_LLD" -flavor link "\$@"
EOF
chmod +x "$WRAPPER"

export CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER="$WRAPPER"
export CARGO_ENCODED_RUSTFLAGS="-Clink-arg=/LIBPATH:${MSVC_LIB_DIR}"$'\x1f'"-Clink-arg=/LIBPATH:${WINSDK_UCRT_DIR}"$'\x1f'"-Clink-arg=/LIBPATH:${WINSDK_UM_DIR}"

cargo build \
  --manifest-path "$CRATE_DIR/Cargo.toml" \
  --release \
  --offline \
  --target x86_64-pc-windows-msvc

echo "Built: $CRATE_DIR/target/x86_64-pc-windows-msvc/release/quad-soma-rs.exe"
