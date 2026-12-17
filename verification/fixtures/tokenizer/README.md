# The tokenizer's vocabulary

`cl100k_base.tiktoken` is the rank file of the `cl100k_base` encoding: one line per token, the
token's bytes in base64 and its rank. nanolize counts source and configuration tokens with
`tiktoken==0.12.0` and this encoding (`TOKENIZER` in [`code_size.py`](../code_size.py)).

tiktoken does not hold the file: it downloads it on first use and keeps it in a cache directory.
nanolize ships it in the wheel and the source distribution instead, so that a size is measured
with no network and no cache, on a build host as in an author's session.
`code_size._tokenizer()` reads this file, checks its digest and builds tiktoken's own
`cl100k_base` encoder from it; `nanolize count-tokens` is the command that counts with it.

| | |
| --- | --- |
| Source | `https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken` |
| SHA-256 | `223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7` |
| Size | 1,681,126 bytes, 100,256 lines |
| Named by | `tiktoken_ext/openai_public.py` of tiktoken 0.12.0: the same address and the same digest |

The digest is `TOKENIZER["ranks_sha256"]`, which every measurement records. A file with other
bytes is refused by name and nothing is downloaded in its place: there is no fallback tokenizer.
`.gitattributes` marks the file as binary, so that no checkout changes its line endings.

## Where it is from

OpenAI publishes the file at the address above for [tiktoken](https://github.com/openai/tiktoken),
which is distributed under the MIT License. The file itself carries no notice of its own; this is
tiktoken's:

```text
MIT License

Copyright (c) 2022 OpenAI, Shantanu Jain

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Replacing it

The file changes only together with the pinned tokenizer: a new `TOKENIZER` record is a new
counting rule, and measurements made under the old one do not compare with it. Put the bytes
here unchanged, write their SHA-256 into `TOKENIZER["ranks_sha256"]` and this page, and run
`python -m unittest tests.test_tokenizer_offline -v`.
