# Nanolize Desktop

A Windows app built on [NVlabs Nanolize](https://github.com/NVlabs/nanolize) with the original interactive viewer. Rust handles the desktop host and core inspection. Python supplies source parsing, discovery, and planning.

![Rust-backed build vs Python original](verification/nanolize-benchmark.png)

The hybrid app scanned Nanolize itself in 5.83 s versus 10.45 s for the Python original, with matching scan JSON. The benchmark includes child processes. See [raw measurements](verification/nanolize-benchmark.json) and [verification details](verification/README.md).

## Build on Windows

Install Rust with the MSVC toolchain and Windows SDK, Python 3.11 or later, and uv. The desktop launcher currently expects Helium at `%LOCALAPPDATA%\imput\Helium\Application\chrome.exe`.

Clone into a folder named `Nanolize`, then run these commands from that folder. The executable looks for the `Nanolize` folder beside it.

```powershell
uv venv .venv --python python --no-project
uv pip install --python .venv/Scripts/python.exe ./upstream
cargo build --release --locked --manifest-path rust/Cargo.toml
Copy-Item rust/target/release/nanolize-desktop.exe ../Nanolize.exe
& ../Nanolize.exe
```

Upstream code and original viewer are vendored under `upstream/`. See the [Apache-2.0 license](LICENSE).
