# Windows x86-64 PE recompile-and-compare gate

This is the Windows-native x64 PE gate used for the rewrite branch.

It follows Zword's native replay rule on a self-contained fixture:

1. compile `fixture.c` to a PE DLL with MSVC (`/O2`);
2. ask the Zword binary to decompile each exported function (`--text`);
3. recompile that pseudocode with MSVC (`/Od`);
4. call the original and recompiled functions on the same deterministic input
   vectors and compare return values and memory writes;
5. when `--candidate` is supplied, run steps 2-4 for the candidate too, compare
   its texts, and measure both binaries with Windows Job Objects on one pinned
   CPU core (wall time, CPU time including children, peak committed memory).

The upstream `benchmarks/replay/native-replay` harness needs Linux/WSL,
clang/lld and its pinned eight-binary corpus. This gate is the first runnable
x86-64 PE slice available on the Windows host; the corpus and upstream Linux
gate remain the reference for later full-parity qualification.

Run with the workspace Python that has pywin32 installed:

```powershell
python benchmarks/windows-x64-pe/gate.py --out .tmp/gate-baseline
python benchmarks/windows-x64-pe/gate.py --candidate target/release/zword-rewrite.exe --out .tmp/gate-candidate
```

Stores are created under `%USERPROFILE%\zword` because Zword rejects stores
under Desktop, Documents and AppData. Each invocation gets a fresh store.
