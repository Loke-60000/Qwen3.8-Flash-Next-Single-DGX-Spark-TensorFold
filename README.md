<p align="center">
  <img src="docs/images/A-flash-header-v51.jpg" alt="Qwen3.8 Flash Next NVFP4 on one DGX Spark. 86 tok/s on one coding request. Prose at 101.1, 174.9, 276.6 and 372.8 tok/s total with 2, 4, 8 and 15 requests at once" width="100%">
</p>

# Qwen3.8 Flash Next on one DGX Spark

This recipe serves Qwen3.8 Flash Next on a single DGX Spark with TensorFold's Zig engine, through an OpenAI-compatible
API on port 8888. One server holds one copy of NVIDIA's FP4 checkpoint and answers three kinds of model id:

- **The stock model** (`Qwen3.8-Flash-Next` by default) for chat, tool calls, reasoning, and image, video and PDF input.
- **Abliterated variants**, picked per request by model name (`Qwen3.8-Flash-Next-abliterated` with `ABLIT=2`),
  without a second copy of the weights.
- **Decision ids** (`Qwen3.8-Flash-Next-decision`, ...) that answer choice, score and yes/no questions from the model's
  own probabilities, without generating text.

This branch, `main-gl`, is a fork of [MiaAI-Lab's recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold).
It adds per-request abliteration, long-conversation caching, a disk tier for prompt states, faster French and German
drafting and the decision API. None of them changes the weights, and the stock model's replies stay the same token for
token. An abliterated id only changes its own requests. MiaAI-Lab's README, with the full recipe reference, is
[README-upstream.md](README-upstream.md), and AI agents that deploy this recipe should read [README-agents.md](README-agents.md).

## Speed

All numbers come from one DGX Spark (GB10, 128 GB) running this branch with up to 15 requests at once. The KV cache
holds keys in fp8 and values in NVFP4, the server drafts with MTP, and replies are greedy.

![Speed by requests at once. Total tok/s, tok/s per request and time to first token, for prose and code, from 1 to 15 requests](docs/images/A-flash-concurrency-v51.jpg)

<details>
<summary>Exact numbers</summary>

Each request decodes 256 tokens from a short prompt, and each number is the median of 3 runs. Thinking is on, so "code" includes the model's
reasoning prose. Total is the sum of the requests' decode speeds.

| Requests at once | Prose, total tok/s | Prose, each request | Prose, first token | Code, total tok/s | Code, each request | Code, first token |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 52.6 | 52.6 | 144 ms | 49.3 | 49.3 | 138 ms |
| 2 | 101.1 | 50.6 | 216 ms | 91.8 | 45.9 | 210 ms |
| 4 | 174.9 | 43.7 | 362 ms | 161.9 | 40.5 | 349 ms |
| 5 | 205.6 | 41.1 | 434 ms | 187.2 | 37.4 | 419 ms |
| 8 | 276.6 | 34.6 | 657 ms | 256.3 | 32.0 | 628 ms |
| 12 | 315.7 | 26.3 | 947 ms | 298.6 | 24.9 | 909 ms |
| 15 | 372.8 | 24.9 | 1,162 ms | 343.2 | 22.9 | 1,115 ms |

</details>

How fast one request decodes depends on the task, because MTP drafting helps most when the model's next tokens are
easy to guess.

![Decode speed by task, one request. Edit code 244-248 tok/s, write code 77.7, English prose 48.9, French prose 44.5](docs/images/A-flash-tasks-v51.jpg)

<details>
<summary>Exact numbers</summary>

Measured with `tools/vocab_bench.py` on one request of 400 tokens with thinking off. The code editing row comes from the
section below.

| Task | Decode tok/s | Drafts kept |
| --- | ---: | ---: |
| Edit code | 244-248 | 92% |
| Write code | 77.7 | 73% |
| English prose | 48.9 | 50% |
| French prose | 44.5 | 52% |
| German prose | 45.6 | 51% |

</details>

Editing code is the fastest case. The reply copies most of the file from the prompt, so the engine drafts those tokens
straight from it and keeps nearly every draft.

![Decode speed when editing code. A 396-line file at 287.8 tok/s, a 76-line file at 244-248 tok/s, new code at 86-87 tok/s](docs/images/A-flash-edit-v51.jpg)

<details>
<summary>Exact numbers</summary>

| Task | Prompt tokens | Output tokens | Decode tok/s | Drafts kept |
| --- | ---: | ---: | ---: | ---: |
| Rename a function in a 396-line file, whole file out | 4,587 | 1,500 | 287.8 | 99.9% |
| Rename a function in a 76-line file, whole file out | 1,161 | 1,125 | 244-248 | 92.4% |
| Write an LRU cache class with tests | 46 | 494 | 86-87 | 72.2% |

</details>

## Long prompts and conversations

The window is 262,144 tokens. Prefill runs at 2,164 to 2,390 tok/s at any length, and decode loses 13% between an
empty context and 209K tokens.

![Speed with long prompts. Prefill 2,164 tok/s at 126K tokens. Decode 86.3 tok/s at no context, down to 75.3 at 209K](docs/images/A-flash-long-context-v51.jpg)

<details>
<summary>Exact numbers</summary>

| Prompt tokens | Prefill seconds | Prefill tok/s |
| ---: | ---: | ---: |
| 3,983 | 1.73 | 2,313 |
| 7,926 | 3.32 | 2,390 |
| 15,775 | 6.68 | 2,364 |
| 31,470 | 13.47 | 2,340 |
| 62,893 | 27.32 | 2,307 |
| 125,713 | 58.18 | 2,164 |

| Context tokens | Decode tok/s | Time to first token (cold) |
| ---: | ---: | ---: |
| 46 | 86.3 | 0.14 s |
| 30,544 | 81.6 | 12.91 s |
| 100,924 | 81.8 | 51.88 s |
| 208,576 | 75.3 | 105.07 s |

</details>

A conversation's next turn resumes from a kept state of its earlier turns instead of reading its whole history again.
Four things keep long agent sessions and their sub-agents cached:

- **Shared pages** (`TF_KV_SHARE`, patch `0018`) keep each kept state's rows on the KV pool's pages, so requests that
  start with the same prompt read the same pages. A system prompt that many sub-agents send at once is prefilled once,
  and a resume copies only the model's 110 MiB recurrent state. It keeps 12 states and is on whenever
  `TF_FLASHNEXT_KV_PAGES` is set.
- **The prompt cache** (`PROMPT_CACHE_GIB`) is the memory for kept states. With shared pages, it pays for the 12 states'
  recurrent parts and the rest of it becomes pool pages.
- **Partial keep** (`TENSORFOLD_PROMPT_CACHE_PARTIAL=1`, patch `0013`) lets a conversation longer than the copy cache
  (`TF_KV_SHARE=0`) keep the furthest state that fits, so its next turn reads only the rest.
- **The disk tier** (`SPILL_GIB`, patch `0012`) writes a state pushed out of memory to the SSD and reads it back when
  its conversation returns. It does the same for states on shared pages.

The disk tier is off by default, because it writes to your SSD. For faster replies in long conversations and agent
sessions, turn it on in `.env`. A 46K-token conversation pushed out of memory then comes back in 0.43 s instead of
being prefilled again in 19.73 s:

```bash
SPILL_GIB=64                    # the disk tier's size
TENSORFOLD_ROWS_RETURNING=1     # write only conversations that came back, so one-off prompts never reach the SSD
SPILL_DAILY_GIB=24              # the most it writes in a day (the default)
```

A 100K-token state takes about 1.6 GiB on disk. `TENSORFOLD_ROWS_RETURNING=1` (patch `0018`) keeps the daily budget for
the conversations that come back. Without it, every evicted state of 16K tokens or more is written.

![Time to first token, cold and cached. A 182K-token conversation takes 86.96 s cold and 0.21 s with 182K tokens cached. A 46K-token conversation takes 19.73 s cold and 0.43 s read back from disk](docs/images/A-flash-next-turn-v51.jpg)

<details>
<summary>Exact numbers</summary>

| Case | Prompt tokens | Cached tokens | Time to first token |
| --- | ---: | ---: | ---: |
| 182K conversation, first turn | 181,602 | 0 | 86.96 s |
| 182K conversation, next turn | 181,623 | 181,504 | 0.21 s |
| 46K conversation, first turn | 45,687 | 0 | 19.73 s |
| 46K conversation, back from the disk tier | 45,687 | 45,568 | 0.43 s |

These numbers use the default settings, `TF_KV_SHARE=12` with `PROMPT_CACHE_GIB=4` and `SPILL_GIB=64`. Two 115K-token
prompts pushed the 46K conversation out of memory before it came back, and its reply matched the cold one. Writing an
evicted 115K-token state to disk can add 1 to 3 s to the turn that pushes it out.

</details>

Sub-agents that start together with one system prompt share it the same way. The first agent prefills it, and the
others wait for its pages instead of prefilling their own copy.

![Sub-agents sharing one system prompt. 14 agents with the same 12K-token system prompt all reply in 19.7 s with shared pages and 81.3 s without, and the server prefills 12K tokens instead of 165K](docs/images/A-flash-swarm-v51.jpg)

<details>
<summary>Exact numbers</summary>

| Agents | Shared pages | Until every agent has replied | First token, median | First token, worst | Tokens prefilled |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | no | 6.9 s | 5.18 s | 5.18 s | 11,820 |
| 4 | no | 23.4 s | 13.51 s | 20.66 s | 47,239 |
| 8 | no | 46.0 s | 32.26 s | 41.51 s | 94,569 |
| 14 | no | 81.3 s | 47.46 s | 78.21 s | 165,289 |
| 1 | yes | 6.8 s | 5.09 s | 5.09 s | 11,827 |
| 4 | yes | 8.2 s | 5.31 s | 5.61 s | 11,951 |
| 8 | yes | 11.0 s | 5.64 s | 6.47 s | 12,001 |
| 14 | yes | 19.7 s | 6.47 s | 13.66 s | 12,397 |

Each agent sends the same 11.8K-token system prompt and its own question and writes up to 128 tokens, with thinking off
and greedy decoding (`tools/swarm_bench.py`). "No" is `TF_KV_SHARE=0`. Both settings give the same 27 replies.

</details>

[docs/long-conversations.md](docs/long-conversations.md) explains how the disk tier spares the SSD and lists its
settings.

## Per-request abliteration

![Stock and abliterated on one DGX Spark. Per-request abliteration needs 81 GiB of weights on one Spark. Two separate models need 162 GiB on two](docs/images/A-flash-abliteration-v46.jpg)

`ABLIT=2` serves the stock model and an abliterated one from the same weights. The abliterated id,
`Qwen3.8-Flash-Next-abliterated`, applies house-qsa refusal directions to the rows of each of its requests (patches
`0006` to `0008`), and requests to the stock id stay untouched.

```bash
ABLIT=2 ./start.sh restart
```

The abliterated model has its safety refusals removed, so read the directions' model card before you serve it.
`ABLIT=1` grafts an abliteration overlay into the checkpoint instead, as
[README-upstream.md](README-upstream.md#ablit-opt-in) describes.

[docs/ablation.md](docs/ablation.md) explains how it works and covers your own abliterated ids and directions files.

## Decision API

A decision id answers choice, score and yes/no questions about an input without generating text. It reads the
probability of each option's label after one pass over the prompt. The questions in one request share that one read of
the input, so each extra question costs only its own few tokens.

![Decision API. 0.19 s for a yes/no answer on a 23-token input and 0.69 s on a 1,262-token input. 26 options cost about the same as 2. Decode keeps 93% of its speed while decisions run beside it](docs/images/A-flash-decision-api-v51.jpg)

![Decisions without generating text. Seconds to answer by number of questions on one input. A 1,262-token input goes from 0.69 s for 1 question to 2.11 s for 16](docs/images/A-flash-decisions-v51.jpg)

<details>
<summary>Exact numbers</summary>

Measured with `tools/decision_latency.py` on an idle server, median of 3 runs. `input_tokens` counts the input text
alone.

| Input tokens | 1 question | 2 | 4 | 8 | 16 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 23 | 0.19 s | 0.31 s | 0.49 s | 0.85 s | 1.59 s |
| 283 | 0.32 s | 0.45 s | 0.63 s | 1.00 s | 1.74 s |
| 1,262 | 0.69 s | 0.82 s | 1.00 s | 1.37 s | 2.11 s |
| 5,313 | 2.46 s | 2.59 s | 2.77 s | 3.15 s | 3.90 s |

| Options in one choice question (1,262-token input) | 2 | 3 | 5 | 10 | 26 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seconds | 0.70 | 0.70 | 0.70 | 0.71 | 0.74 |

A request that decodes 80.7 tok/s alone keeps 74.7 tok/s while decisions arrive back to back beside it, but the decisions
wait longer. A 1-question decision then takes 4.2 s instead of 0.32 s on a 283-token input, and 35.4 s instead of 2.45 s
on a 5,313-token one. `TENSORFOLD_DECISION_SHARE` sets that balance (see
[docs/decision-api.md](docs/decision-api.md#under-load)).

</details>

Turn decision ids on with one line in `.env`, then restart:

```bash
TENSORFOLD_DECISION_IDS=Qwen3.8-Flash-Next-decision=Qwen3.8-Flash-Next
```

Request shapes, examples for both endpoints and the load settings are in [docs/decision-api.md](docs/decision-api.md).

## Requirements

- A DGX Spark (or another GB10 system with 128 GB unified memory) with nothing else large on the GPU. `start.sh` needs
  about 107 GiB of `MemAvailable` at start and stops below that.
- Docker with the NVIDIA container runtime, and your user in the `docker` group.
- About 160 GB of free disk on a fresh machine, for the checkpoint (about 96 GiB, under `~/.cache/huggingface`),
  the image and room to keep 100 GB free. With the disk tier on, it also keeps `SPILL_MIN_FREE_GIB` free.
- A Hugging Face token (`HF_TOKEN` or `hf auth login`) is optional. The checkpoint is public, but `ABLIT=1` needs a token.

## Quick start

```bash
git clone https://github.com/Loke-60000/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold.git
cd Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold
./start.sh
```

The first run builds the image (TensorFold v1.3.7 plus `patches/0002` to `0028`) and downloads the checkpoint
(about 96 GiB). Later starts only load the weights, and `start.sh` prints `Qwen3.8-Flash-Next is now LIVE! on
port 8888` once a smoke test passes.

```bash
curl -s http://<spark-address>:8888/v1/models
curl -s http://<spark-address>:8888/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen3.8-Flash-Next",
  "messages": [{"role": "user", "content": "Write a Python fibonacci function."}],
  "max_tokens": 1000}'
```

Any OpenAI client works with `base_url = "http://<spark-address>:8888/v1"`. The model thinks before it answers, so give
replies enough `max_tokens`.

```bash
./start.sh restart        # after changing .env
./stop.sh
docker logs -f qwen38-flash-next-tf
```

## Configuration

Settings go in `.env` beside `start.sh` as `KEY=value` lines, which are read and never run.
[docs/configuration.md](docs/configuration.md) lists this branch's settings and the ones the benchmarks ran with.
MiaAI-Lab's settings (window, sampling, vision, video, PDF, KV format) are in [README-upstream.md](README-upstream.md#configuration).

## Patches

`scripts/prepare.sh` applies these on top of TensorFold v1.3.7 (`b3366549`). If you'd rather read them as commits,
they're on [Lokinfer](https://github.com/Loke-60000/lokinfer/tree/main-gl), the engine fork, branch `main-gl`.

| Patch | What it does | By |
| --- | --- | --- |
| `0002` | an image budget of 16,384 tokens (NVIDIA's quantized vision tower, MiaAI-Lab's `0001`, is part of TensorFold v1.3.7) | MiaAI-Lab |
| `0003` | `--kv-cache fp8` for Flash Next | MiaAI-Lab |
| `0004` | an MXFP8 prompt tile, for 7 to 9% faster prefill | MiaAI-Lab |
| `0005` | video input on the CUDA engine | chai-md, rebased by MiaAI-Lab |
| `0006` to `0008` | per-request abliteration and identities | Loke-60000 |
| `0009` to `0011` | fp8 and NVFP4 KV rows on the shared page pool | Loke-60000 |
| `0012` | `TENSORFOLD_ROWS_MIN_TOKENS` for the disk tier | Loke-60000 |
| `0013` | partial keep for conversations past the cache | Loke-60000 |
| `0014` | `TF_FLASHNEXT_DRAFT_VOCAB`, a draft vocabulary per language | Loke-60000 |
| `0015` | decisions run in steps beside decoding requests, through an identity | Loke-60000 |
| `0016` | `TENSORFOLD_DECISION_IDS`, decision model ids | Loke-60000 |
| `0017` | a decision's questions read their shared input once | Loke-60000 |
| `0018` | `TF_KV_SHARE` for Flash Next, kept prompt states on the shared page pool, and `TENSORFOLD_ROWS_RETURNING` | Loke-60000 |
| `0019` | documents the settings the patches add, so TensorFold's environment-names check passes | Loke-60000 |
| `0020` | `TENSORFOLD_ROWS_KEY_FILE`, the disk tier's files encrypted with AES-256-GCM | Loke-60000 |
| `0021` | admission counts only the pool pages eviction can really free | Loke-60000 |
| `0022`, `0025` | `TENSORFOLD_ROWS_ASYNC`, disk-tier writes behind the decoding streams instead of pausing them | Loke-60000 |
| `0023` | `TENSORFOLD_ROWS_COMPRESS`, lossless packing of the disk tier's files | Loke-60000 |
| `0024` | `TENSORFOLD_ROWS_RETURNING` for the copy cache too | Loke-60000 |
| `0026` | `TENSORFOLD_PREEMPT_TURN`, decoding requests take turns on disk when others wait | Loke-60000 |
| `0027` | `TF_FLASHNEXT_PROMPT_MX_EXACT`, a faster prefill tile with the exact kernels' bits | Loke-60000 |
| `0028` | faster page release at the end of long requests, Windows build and test fixes | Loke-60000 |

The patches are tested with `tools/exact.py`, `tools/toolcheck.py`, `tools/disk_check.py` and the engine's host tests.
Drafted replies, concurrent replies and replies resumed from disk all match a plain one-at-a-time reply, and applying
the patches to `b3366549` gives back exactly the tree that was tested.

## License

This repository's scripts are under MIT (see [LICENSE](LICENSE)). The model weights aren't part of this repository.
NVIDIA's FP4 checkpoint is under the [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/),
and its base model, Qwen3.8 Flash Next, is under the Qwen Community License 1.0. The image is built on NVIDIA's PyTorch
container, whose software is under NVIDIA's own license terms, printed at every start. TensorFold and the
patches to it are under TensorFold's licenses.

## Credits

- **Recipe:** [MiaAI-Lab](https://github.com/MiaAI-Lab) (Mia's AI Lab), whose
  [Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold)
  this branch builds on, with patches `0002` to `0005`. Everything credited in [CREDITS.md](CREDITS.md) applies here.
- **Engine:** [TensorFold](https://github.com/ashhart/TensorFold) v1.3.7 by Ash Hart ([ashhart](https://github.com/ashhart))
  and the TensorFold contributors, for the Flash Next CUDA engine, the prompt cache and its disk tier, the
  `/v1/decisions` and `/v1/systemone` routes and MTP drafting. The Zig CUDA serving path is by Jürgen Schmied
  ([jschmied](https://github.com/jschmied)).
- **Video input (patch `0005`):** [chai-md](https://github.com/chai-md).
- **French and German draft lists:** from MiaAI-Lab's `lang-draft-vocabs` branch, which took them from the language
  draft vocabularies by Javier ([jvr0x](https://github.com/jvr0x)).
- **Abliteration:** the "house-qsa" abliteration is [drowzeys](https://huggingface.co/drowzeys)'s Keys overlay
  ([drowzeys/keys-Qwen3.8-Flash-Next-NVFP4-FP4-QAD-house-qsa-L3-47](https://huggingface.co/drowzeys/keys-Qwen3.8-Flash-Next-NVFP4-FP4-QAD-house-qsa-L3-47)).
  `ABLIT=2` serves it per request as directions
  ([Loke-60000/Qwen3.8-Flash-Next-FP4-Local-house-qsa-directions](https://huggingface.co/Loke-60000/Qwen3.8-Flash-Next-FP4-Local-house-qsa-directions)).
- **Model:** [Qwen3.8 Flash Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team (Alibaba).
- **Checkpoint:** NVIDIA's [FP4 QAD export](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) (Model Optimizer).
- **Lab patches `0006` to `0028`, benchmarks and this README:** Loke-60000.
- **Card photos:** public domain, from NASA (Apollo 8, Apollo 17, the International Space Station, the Solar Dynamics
  Observatory, Armstrong Flight Research Center, and Cassini with JPL-Caltech and the Space Science Institute) and NOAA,
  through Wikimedia Commons.
- **Card typeface:** [IBM Plex Sans](https://github.com/IBM/plex), SIL Open Font License.
- **DGX Spark drawing on the cards:** by Loke-60000, not published separately. NVIDIA, DGX Spark and Qwen are trademarks of
  their owners.
