
# Native Linux knowledge-query (opt-in)

For Linux only, build the existing package and binary with
`cargo build --locked --release --manifest-path rust/Cargo.toml --features native-knowledge-cli`.
The existing `sub-nano-rust knowledge-query` grammar runs the same parser,
fixed package validation, SHA-256, privacy checks, case folding and query
code used on Windows. The default Windows GUI and Windows console/NTFS
reader are unchanged. No separate application or data conversion is needed.

Ordinary Linux packages must contain the same exact six files, under
ordinary directories. Use a Linux system with genuine procfs. All ancestor
directories are acquired relative to retained descriptors with no-follow.
Individual files are first pinned with `O_PATH | O_NOFOLLOW`, with ordinary
type and one-link checks before opening the pinned object through local
`/proc/self/fd`; input is bounded, and the reader rechecks directory
inventory, input metadata and pathname bindings. This deliberately refuses
links, special files, malformed or changing packages and traversal. No
filesystem snapshot, hostile same-account, mount-namespace, or all-Linux
distribution compatibility guarantee is made. See the Linux
[open(2)](https://man7.org/linux/man-pages/man2/open.2.html) and
[fstatfs(2)](https://man7.org/linux/man-pages/man2/fstatfs.2.html) interfaces.

Linux without the opt-in feature refuses to build the application. The
optional reader exposes no Linux writer, planner, Inspect/Discover, MCP,
GUI, installer or desktop routes. A branch-only Ubuntu job compares real
subprocess results and Linux refusal paths with pinned NVIDIA Nanolize;
Windows retains its original feature and feature-off GUI/read-route gates.
