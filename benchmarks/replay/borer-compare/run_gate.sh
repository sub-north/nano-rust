#!/usr/bin/env bash
# Runs the whole zword-versus-Borer gate. Required environment: ZWORD_BIN, ZWORD_MCP_BIN,
# BORER_BIN, BENCH_OUT. See README.md for the optional knobs.
# Usage: run_gate.sh [step ...]   (default: every step in order)
set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${ZWORD_BIN:?set ZWORD_BIN}" "${ZWORD_MCP_BIN:?set ZWORD_MCP_BIN}" "${BORER_BIN:?set BORER_BIN}" "${BENCH_OUT:?set BENCH_OUT}"
export BENCH_CORPUS="${BENCH_CORPUS:-$HOME/zword-bench/corpus}"
export BENCH_WORK="${BENCH_WORK:-$HOME/zword-bench/work/$(basename "$BENCH_OUT")}"
export PYTHONDONTWRITEBYTECODE=1 BORER_NO_UPDATE_CHECK=1
if [ -z "${QEMU_AARCH64:-}" ] && [ -x "$HOME/zword-bench/tools/qemu-aarch64" ]; then
  export QEMU_AARCH64="$HOME/zword-bench/tools/qemu-aarch64"
fi
mkdir -p "$BENCH_OUT" "$BENCH_WORK"
steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(manifest m1_sweep inventory m2_first m3_warm m4_quality m6_agent m5_replay summarize)
status=0
for step in "${steps[@]}"; do
  echo "=== $step $(date -u +%FT%TZ) load=$(cut -d' ' -f1 /proc/loadavg)"
  python3 "$here/$step.py" || { echo "!!! $step exited with $?"; status=1; [ "$step" = manifest ] && exit 1; }
done
exit $status
