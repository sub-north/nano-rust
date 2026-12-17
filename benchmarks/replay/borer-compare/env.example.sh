# Source this, then run run_gate.sh. Adjust the tool paths for the build under test.
export ZWORD_BIN="$HOME/zword-bench/src-e2c7ac3/target/release/zword"
export ZWORD_MCP_BIN="$HOME/zword-bench/src-e2c7ac3/target/release/zword-mcp"
export ZWORD_SRC="$HOME/zword-bench/src-e2c7ac3"       # optional: records the commit in the manifest
export BORER_BIN="$HOME/zword-bench/peers/borer-v0.3.0/borer"
export BENCH_CORPUS="$HOME/zword-bench/corpus"
export BENCH_WORK="$HOME/zword-bench/work/baseline"     # local ext4; stores and caches live here
export BENCH_OUT="$HOME/zword-bench/results/baseline"   # result JSON; copy into benchmarks/results/<label>
export PYTHONDONTWRITEBYTECODE=1
export QEMU_AARCH64="$HOME/zword-bench/tools/qemu-aarch64"   # only needed when qemu-aarch64 is not on PATH (metric 5)
