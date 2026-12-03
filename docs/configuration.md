# Configuration

Settings go in `.env` beside `start.sh` as `KEY=value` lines, which are read and never run. After a change, run
`./start.sh restart`. MiaAI-Lab's settings (window, sampling, vision, video, PDF, KV format) are in
[README-upstream.md](../README-upstream.md#configuration). This branch adds:

| Setting | Default | What it does |
| --- | --- | --- |
| `ABLIT` | `0` | `2` also serves `<SERVED_NAME>-abliterated`, abliterated per request from the same weights (patches `0006` to `0008`). `1` grafts an overlay into the checkpoint instead. |
| `TENSORFOLD_IDENTITIES` | off | More abliterated ids, as `id=file` entries. A file is a local safetensors path or `hf:owner/repo/path[@revision]`. |
| `PROMPT_CACHE_GIB` | engine's | The prompt cache's cap. The engine gives it at most half of the memory free after the page pool. |
| `TENSORFOLD_PROMPT_CACHE_PARTIAL` | `1` | A conversation past the cache keeps the furthest state that fits (patch `0013`). |
| `SPILL_GIB` | off | The disk tier's size in GiB, under `SPILL_DIR` (patch `0012`). |
| `SPILL_DIR` | `~/.cache/tensorfold-qwen38/spilled` | Where the disk tier writes. |
| `SPILL_DAILY_GIB` | `24` | The most the disk tier writes in a day. |
| `SPILL_MIN_FREE_GIB` | `200` | Free disk the disk tier always leaves. |
| `TENSORFOLD_ROWS_MIN_TOKENS` | `16384` | Shorter states stay off the disk, since prefilling them costs less than writing them. |
| `TENSORFOLD_ROWS_RETURNING` | off | `1`: with `TF_KV_SHARE`, the disk tier writes an evicted state only when its conversation came back, a later prompt resumed it, or it is a shared system cut (patch `0018`). One-off prompts never reach the SSD. With `TF_KV_SHARE=0` it applies to the copy cache (patch `0024`). |
| `TENSORFOLD_ROWS_ASYNC` | off | `1`: with `TF_KV_SHARE`, an evicted state is written to disk behind the decoding streams instead of pausing them, and a conversation that comes back during the write waits for it (patches `0022`, `0025`). Each write in flight can use up to 1 GiB of memory for its copy. |
| `TENSORFOLD_ROWS_COMPRESS` | off | `1`: the disk tier packs its files without loss before writing (and before sealing with `ROWS_KEY_FILE`), about 1.4x smaller for bf16 states. Reading back costs about 2.3 s of CPU per GiB, so turn it on only when disk space or the daily budget is the limit (patch `0023`). |
| `TENSORFOLD_PREEMPT_TURN` | off | Tokens a decoding request keeps its lane while others wait, for example `1024`. When a request waits for a lane or pool room, the request whose turn began first parks its state on disk and comes back when a lane frees, with the same reply. Needs `TF_KV_SHARE`, the disk tier (`SPILL_GIB`) and `TENSORFOLD_ROWS_ASYNC=1`; the engine logs at start whether turns are on and, if not, why (patch `0026`). |
| `TENSORFOLD_PREEMPT_DAILY_GIB` | `1024` | The most that parked requests write to disk in a day, counted apart from `SPILL_DAILY_GIB`. When it is spent, requests queue as without turns. |
| `TF_FLASHNEXT_PROMPT_MX_EXACT` | off | `1`: wide prompt projections take a faster tile that keeps the exact kernels' bits, about 4% faster prefill than the exact kernels. Without it, `TF_FLASHNEXT_PROMPT_MX128` gives about 9% but is not bit-exact (patch `0027`). |
| `ROWS_KEY_FILE` | off | A key file (32 raw bytes or 64 hex digits) that encrypts the states the disk tier writes, with AES-256-GCM (patch `0020`). Someone who copies the disk then can't read the conversations. Keep it outside `SPILL_DIR`, readable by the owner only: `start.sh` mounts it read-only and refuses a key inside `SPILL_DIR`. Make one with `head -c 32 /dev/urandom > ~/.config/rows.key && chmod 600 ~/.config/rows.key`. |
| `DRAFT_VOCAB` | built-in | The tokens the draft head can propose (patch `0014`). Empty keeps the built-in list, `all` allows every token, and a list file gives your own list. `scripts/draft-vocab-fr-de.txt` adds French and German, for +10% and +18% decode with English and code unchanged. |
| `TENSORFOLD_DECISION_IDS` | off | Decision model ids, as `id=base` entries (patches `0015` to `0017`). |
| `TENSORFOLD_ULTRAFAST_IDS` | off | Faster ids that are not exact, as `id=base` entries, for example `Qwen3.8-Flash-Next-ultrafast=Qwen3.8-Flash-Next` (patch `0030`). A request naming one shares a set of experts across its verify rows, keeps a draft close to the best, and drafts 8 deep. Requests that name other ids keep their exact replies, also beside ultrafast ones. See [ultrafast.md](ultrafast.md) for what it costs and the `TF_FLASHNEXT_ULTRAFAST_*` settings. |
| `MTP_DISTILLED` | `0` | `1`: prestonlogan's distilled MTP draft head in place of NVIDIA's, downloaded once (~1.2 GB) and converted into a checkpoint folder that links the rest. Drafts are checked, so replies are the same. |
| `TF_FLASHNEXT_MTP_QSA_GUIDE` | off | `1`: drafts past 65,536 tokens attend to the key blocks the model's layer 43 picked in the last verify, plus the 64 newest tokens (patch `0029`). Replies are the same. |
| `TENSORFOLD_DECISION_SHARE` | `0.1` | The share of the engine's time that decisions may take while other requests decode. |
| `TENSORFOLD_DECISION_ROWS` | `256` | The prompt rows a decision feeds in one step, beside decoding requests. |
| `TENSORFOLD_DECISION_MAX_TOKENS` | `16384` | The longest decision prompt. |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | `9` | Memory the engine leaves free. Raise it when other services share the Spark. The lab runs 15 beside about 8 GiB of speech and embedding services. |
| `TF_FLASHNEXT_KV_PAGES_ALL` | `1` | With `TF_FLASHNEXT_KV_PAGES`, every request takes its caches from the page pool, which the engine allocates at load. With `0`, a request that runs alone takes its caches from the driver when it starts, outside the reserve. On a Spark shared with other services, a long prompt then fails with "the GPU had no memory left for this request's caches", or the kernel kills a service to make room. Replies stay the same (`exact.py`), and a request that doesn't fit yet waits for pages. |
| `TF_KV_SHARE` | `12` with `TF_FLASHNEXT_KV_PAGES` | Kept prompt states keep their rows on the page pool (patch `0018`). Requests that start with the same prompt, like sub-agents with one system prompt, fill it once and share its pages, and a resume copies only the 110 MiB recurrent part instead of the whole state. The value is the number of states kept in memory. Their slots come out of `PROMPT_CACHE_GIB`, and the rest of it becomes pool pages. On one Spark, 14 requests sharing a 15k-token system prompt took 16.9 s instead of 81.3, and the next turn of a 129k conversation took 0.8 s. Replies stay the same (`exact.py`, `tools/swarm_bench.py --compare`). `0` goes back to the copy cache. |
| `TF_FLASHNEXT_ENGINE_PAGED` | off | `1` plans the engine's own stream as a pool lane, so the 262,144-token window it sets aside (4.12 GiB) becomes pool pages. The engine then really uses that memory, so leave it off when other services share the Spark. |

## Settings behind the benchmarks

The numbers in the [README](../README.md) were measured with these settings:

```bash
PARALLEL=15
KV_DTYPE=fp8
TF_FLASHNEXT_KV4=values
TF_FLASHNEXT_KV_PAGES=256
TF_KV_SHARE=12
TENSORFOLD_MEMORY_RESERVE_GIB=15
PROMPT_CACHE_GIB=4
SPILL_GIB=64
DRAFT_VOCAB=/home/<you>/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/scripts/draft-vocab-fr-de.txt
TENSORFOLD_DECISION_IDS=Qwen3.8-Flash-Next-decision=Qwen3.8-Flash-Next
VISION=1
PDF=1
VIDEO=1
```
