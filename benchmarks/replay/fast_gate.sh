#!/usr/bin/env bash
# zword-only fast gate: every correctness row of the Borer gate and the Ghidra comparison,
# zword run in parallel on FAST_CPUS (default 3-10), competitors from the competitor-output
# cache (benchmarks/replay/competitor-cache). See benchmarks/replay/fast-gate/README.md.
# Required: ZWORD_BIN, ZWORD_MCP_BIN, ZWORD_SRC, BORER_BIN, FAST_OUT.
# Usage: fast_gate.sh            run, then compare with the baselines
#        fast_gate.sh compare D  compare an existing fast gate result directory again
set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${1:-run}" = run ]; then
  : "${ZWORD_BIN:?set ZWORD_BIN}" "${ZWORD_MCP_BIN:?set ZWORD_MCP_BIN}" "${ZWORD_SRC:?set ZWORD_SRC}" \
    "${BORER_BIN:?set BORER_BIN}" "${FAST_OUT:?set FAST_OUT}"
fi
export PYTHONDONTWRITEBYTECODE=1 BORER_NO_UPDATE_CHECK=1
export BENCH_CORPUS="${BENCH_CORPUS:-$HOME/zword-bench/corpus}"
export COMPETITOR_CACHE="${COMPETITOR_CACHE:-$HOME/zword-bench/competitor-cache}"
if [ -z "${QEMU_AARCH64:-}" ] && [ -x "$HOME/zword-bench/tools/qemu-aarch64" ]; then
  export QEMU_AARCH64="$HOME/zword-bench/tools/qemu-aarch64"
fi
# The driver is pinned to the job CPUs too (fast_gate.py also sets its own affinity).
exec taskset -c "${FAST_CPUS:-3-10}" python3 "$here/fast-gate/fast_gate.py" "$@"
