<p>
<picture><img src="docs/assets/readme/hero/top.gif" width="100%" align="top"
  alt="nanolize Code with Agents. One line in a terminal: an agent (claude, codex, gemini, deepseek), nanolize, a repository."></picture><picture><img src="docs/assets/readme/hero/row-left.png" width="6.77%" align="top"
  alt=""></picture><a href="https://nvlabs.github.io/nanolize/"><picture><img src="docs/assets/readme/hero/project-page.png" width="15%" align="top"
  alt="Project page"></picture></a><picture><img src="docs/assets/readme/hero/gap-1.png" width="1.041%" align="top"
  alt=""></picture><a href="https://nvlabs.github.io/nanolize/doc"><picture><img src="docs/assets/readme/hero/document.png" width="13.229%" align="top"
  alt="Document"></picture></a><picture><img src="docs/assets/readme/hero/gap-2.png" width="1.041%" align="top"
  alt=""></picture><a href="#quick-start"><picture><img src="docs/assets/readme/hero/quick-start.png" width="13.75%" align="top"
  alt="Quick start"></picture></a><picture><img src="docs/assets/readme/hero/gap-3.png" width="1.041%" align="top"
  alt=""></picture><a href="https://arxiv.org/abs/2612.10354"><picture><img src="docs/assets/readme/hero/tech-report.png" width="14.479%" align="top"
  alt="Tech Report"></picture></a><picture><img src="docs/assets/readme/hero/gap-4.png" width="1.041%" align="top"
  alt=""></picture><a href="https://discord.gg/dfVuTAB4GD"><picture><img src="docs/assets/readme/hero/discord.png" width="11.145%" align="top"
  alt="Discord"></picture></a><picture><img src="docs/assets/readme/hero/gap-5.png" width="1.041%" align="top"
  alt=""></picture><picture><img src="docs/assets/readme/hero/wechat.png" width="11.458%" align="top"
  alt="WeChat"></picture><picture><img src="docs/assets/readme/hero/row-right.png" width="8.95%" align="top"
  alt=""></picture><picture><img src="docs/assets/readme/hero/bottom.png" width="100%" align="top"
  alt="Join the nanolize community to ask questions, share nano repositories, and discuss ideas."></picture>
</p>

## 💡 Rewrite any repo into a nano one, and keep every behavior you want.

Agents write more of our code every day, and codebases bloat. Bloat is cognitive load. Agents pay for it in tokens, every time they read, edit or run the code. *nanolize* rewrites the code so that every one of those tasks costs less. Install *nanolize* once, name a repository, and the coding agent you already use does the rewrite.

🎬 Watch the *nanolize* video on **[YouTube](https://youtu.be/xcmsp6PqqwI)**.

🎓 Watch the *nanolize* tutorial video on **[YouTube](https://www.youtube.com/watch?v=M8on5zC0rvE)**.

## Quick Start

### Installation

*nanolize* needs Python 3.11+, Git, and a logged-in coding agent. Claude Code and Gemini runners also need `bwrap` (bubblewrap).

1. Install the runtime and put `nanolize` on the `PATH` your agent starts with:

```bash
uv tool install --python 3.12 git+https://github.com/NVlabs/nanolize.git
nanolize --version
```

<details>
<summary>Without <code>uv</code> (<code>pipx</code> or standard <code>venv</code>)</summary>

```bash
# With pipx
pipx install git+https://github.com/NVlabs/nanolize.git

# Or with standard venv
python3 -m venv ~/.local/share/nanolize/venv
~/.local/share/nanolize/venv/bin/pip install git+https://github.com/NVlabs/nanolize.git
mkdir -p ~/.local/bin && ln -sf ~/.local/share/nanolize/venv/bin/nanolize ~/.local/bin/nanolize
```

</details>

2. Add the plugin to your agent (or start the MCP server directly with `nanolize serve` in any other MCP client):

```bash
# Claude Code
claude plugin marketplace add https://github.com/NVlabs/nanolize.git
claude plugin install nanolize@nanolize

# Codex
codex plugin marketplace add https://github.com/NVlabs/nanolize.git
codex plugin add nanolize@nanolize

# Gemini (Antigravity CLI)
agy plugin install https://github.com/NVlabs/nanolize.git
```

### *nanolize* your repo in one line

Start a conversation next to a clean Git checkout and invoke *nanolize*:

```text
/nanolize:nanolize path/to/repo        # Claude Code
$nanolize path/to/repo                 # Codex
/nanolize path/to/repo                 # Gemini (Antigravity CLI)
```

A local page opens where you choose the capabilities to keep and press **Submit**. Append `scope=all unattended=on` to run end-to-end without interaction.

Runs never touch your checkout or branch: all work stays in `nanolize-runs/<repository>/` on separate branches, with no merges or uploads unless requested. Run `nanolize stop` to shut down leftover background processes.

## Examples

Representative repositories rewritten by *nanolize* across domains and languages. All 23 nano repositories are published under [`github.com/nanolize`](https://github.com/nanolize), with side-by-side demos on the [project page](https://nvlabs.github.io/nanolize/).

| Repository | Nano | Area | Language | Tokens | Checks | Scope |
|---|---|---|---|---:|---:|---|
| [facebookresearch/detectron2](https://github.com/facebookresearch/detectron2) | [detectron2-nano](https://github.com/nanolize/detectron2-nano) | Object detection | Python | −36.0% | 222/222 | All |
| [huggingface/accelerate](https://github.com/huggingface/accelerate) | [accelerate-nano](https://github.com/nanolize/accelerate-nano) | Distributed training | Python | −42.5% | 153/153 | All |
| [NVlabs/LongLive](https://github.com/NVlabs/LongLive) | [longlive-nano](https://github.com/nanolize/longlive-nano) | Video generation | Python | −72.3% | 36/36 | Selected |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | [llama.cpp-nano](https://github.com/nanolize/llama.cpp-nano) | LLM inference | C++ | −94.8% | 104/104 | Selected |
| [facebook/react](https://github.com/facebook/react) | [react-nano](https://github.com/nanolize/react-nano) | Web UI | JavaScript | −85.6% | 52/52 | Selected |
| [lz4/lz4](https://github.com/lz4/lz4) | [lz4-nano](https://github.com/nanolize/lz4-nano) | Compression | C | −60.7% | 31/31 | Selected |
| [seanmonstar/httparse](https://github.com/seanmonstar/httparse) | [httparse-nano](https://github.com/nanolize/httparse-nano) | HTTP parsing | Rust | −45.7% | 22/22 | All |
| [google/uuid](https://github.com/google/uuid) | [uuid-nano](https://github.com/nanolize/uuid-nano) | Identifiers | Go | −62.0% | 53/53 | All |
| [flightcontrolhq/superjson](https://github.com/flightcontrolhq/superjson) | [superjson-nano](https://github.com/nanolize/superjson-nano) | Serialization | TypeScript | −31.4% | 10/10 | All |

<details>
<summary>14 more benchmark repositories (all 23 pass 1,318/1,318 frozen checks)</summary>

| Repository | Nano | Area | Language | Tokens | Checks | Scope |
|---|---|---|---|---:|---:|---|
| [nerfstudio-project/nerfstudio](https://github.com/nerfstudio-project/nerfstudio) | [nerfstudio-nano](https://github.com/nanolize/nerfstudio-nano) | 3D reconstruction | Python | −48.5% | 28/28 | All |
| [mit-han-lab/llm-awq](https://github.com/mit-han-lab/llm-awq) | [llm-awq-nano](https://github.com/nanolize/llm-awq-nano) | LLM quantization | Python | −50.1% | 35/35 | All |
| [deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer) | [deepinfer-nano](https://github.com/nanolize/deepinfer-nano) | LLM serving | Python | −19.8% | 47/47 | All |
| [morluto/rea](https://github.com/morluto/rea) | [rea-nano](https://github.com/nanolize/rea-nano) | Reverse engineering | TypeScript | −99.2% | 8/8 | Selected |
| [ai/nanoid](https://github.com/ai/nanoid) | [nanoid-nano](https://github.com/nanolize/nanoid-nano) | ID generation | JavaScript | −62.4% | 6/6 | Selected |
| [antfu/utils](https://github.com/antfu/utils) | [antfu-utils-nano](https://github.com/nanolize/antfu-utils-nano) | Utilities | TypeScript | −47.6% | 18/18 | Selected |
| [psf/requests](https://github.com/psf/requests) | [requests-nano](https://github.com/nanolize/requests-nano) | HTTP client | Python | −40.1% | 101/101 | All |
| [pallets/click](https://github.com/pallets/click) | [click-nano](https://github.com/nanolize/click-nano) | Command-line interfaces | Python | −39.1% | 102/102 | All |
| [pypa/packaging](https://github.com/pypa/packaging) | [packaging-nano](https://github.com/nanolize/packaging-nano) | Python packaging | Python | −47.5% | 123/123 | All |
| [tqdm/tqdm](https://github.com/tqdm/tqdm) | [tqdm-nano](https://github.com/nanolize/tqdm-nano) | Progress bars | Python | −39.5% | 77/77 | All |
| [more-itertools/more-itertools](https://github.com/more-itertools/more-itertools) | [more-itertools-nano](https://github.com/nanolize/more-itertools-nano) | Iterator tools | Python | −59.2% | 10/10 | All |
| [jab/bidict](https://github.com/jab/bidict) | [bidict-nano](https://github.com/nanolize/bidict-nano) | Data structures | Python | −51.7% | 53/53 | All |
| [hukkin/tomli](https://github.com/hukkin/tomli) | [tomli-nano](https://github.com/nanolize/tomli-nano) | TOML parsing | Python | −46.7% | 17/17 | All |
| [theskumar/python-dotenv](https://github.com/theskumar/python-dotenv) | [python-dotenv-nano](https://github.com/nanolize/python-dotenv-nano) | Configuration | Python | −48.2% | 10/10 | All |

</details>

> **Notes:** **Tokens** measures reduction excluding tests, non-code, and carried-unchanged files (source + config for the 9 full-repo Python benchmarks, averaging −45.3%; source tokens for the 14 multi-language repos, averaging −58.8%; `Selected` originals include unselected features). **Checks** counts frozen behavior checks passing out of those passing on the original (1,318/1,318 across all 23 repos).

## Documentation

| Guide | Description |
|---|---|
| [Docs Home](https://nvlabs.github.io/nanolize/doc) | Full documentation, concepts, verification model, FAQ, and other agents (e.g. `pi`) |
| [Options & CLI](https://nvlabs.github.io/nanolize/doc/reference/options/) | Run flags (`scope`, `parallel`, `pair`, `carry`, `untested`, `performance`) and CLI reference |
| [Guides](https://nvlabs.github.io/nanolize/doc/guides/run-page/) | Live run page, unattended runs, keeping code unchanged, and Slurm clusters |
| [中文手册](docs/manual.zh-CN.md) | Complete Chinese user manual |

## How to contribute

Pull requests are welcome. Before pushing, run the test suites:

```bash
python -m unittest discover -s tests -v
node --test tests/*.test.cjs tests/*.test.mjs
```

## License
- *nanolize* is released under the Apache 2.0 license.

## Acknowledgement
- [REA](https://github.com/morluto/rea): the plugin structure takes inspiration from REA.
- [codegraph](https://github.com/colbymchenry/codegraph): the structure index of a repository is built by codegraph.
