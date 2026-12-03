# Ultrafast ids: faster replies that aren't exact

Patch 0030 gives a model or an identity a second model id that decodes faster. A request that names it answers as its
base, on the same server and weights, but the server is allowed to be less exact for it. Requests that name the exact
ids keep their replies token for token, also while ultrafast requests run in the same decode round.

## Turning it on

```sh
TENSORFOLD_ULTRAFAST_IDS=Qwen3.8-Flash-Next-ultrafast=Qwen3.8-Flash-Next ./start.sh restart
```

Each entry is `id=base`, and several entries go apart by commas or newlines. The base is `SERVED_NAME`, an alias or a
`TENSORFOLD_IDENTITIES` id, so with `ABLIT=2` an entry like
`Qwen3.8-Flash-Next-abliterated-ultrafast=Qwen3.8-Flash-Next-abliterated` gives the abliterated model its own ultrafast
id. `GET /v1/models` lists every id. The setting can also go in `.env`, like every `TENSORFOLD_*` setting.

Only the Flash Next engine on CUDA has the ultrafast path. Elsewhere an ultrafast id answers as its base, exactly.

## What changes

Speculative decoding drafts a few tokens ahead, and the model checks them in one pass, a verify pass, that keeps the
drafts it agrees with. For its own requests only, ultrafast changes which experts a verify pass reads, which drafts it
keeps and how far ahead it drafts.

| | Exact ids | Ultrafast ids | Settings |
| --- | --- | --- | --- |
| Experts for a token in a verify pass | its own 10 best | its 4 best for sure, the rest from a set shared by the pass's rows | `TF_FLASHNEXT_ULTRAFAST_MOE_*` |
| A greedy draft is kept when | it is the best token | it is among the 3 best and within 2 logits of the best | `_ACCEPT_TOPK`, `_ACCEPT_MARGIN` |
| A sampled draft is kept with | the model's probability | about 1.4 times it (e^0.35) | `_ACCEPT_SOFT` |
| Drafts in a row | up to 6 (8 greedy), stop below 40% chance | up to 8, stop below 10% | `_DRAFTS`, `_CONFIDENCE` |

The shared set reads fewer experts from memory in each pass, which is where most of a decode step's time goes. It
starts with the experts the pass's exact rows pick and each ultrafast token's 4 best, then grows by routing weight up
to 18 experts, or 2 more for each ultrafast row past 9, at most 64. Each ultrafast token then takes up to 10 of its best
experts inside the set. The exact rows' experts are picked first and never changed, which is why their replies stay
exact.

## What it costs

- **Replies are not the model's own.** On the Spark, 0 of 6 greedy replies matched the exact id's word for word (1 of
  6 for an abliterated identity). They read correctly, tool calls passed (`tools/toolcheck.py` 3/3) and an 80K-token
  needle was found. Answer quality hasn't been measured on a benchmark, so check it on your own tasks before relying
  on it.
- **A reply depends on what runs beside it.** The requests in one pass share the expert set, so the same prompt can
  give a different reply while other requests run. Alone, it gives the same reply every time.
- **Sampling leans toward the drafts.** Above temperature 0, a draft is kept more often than the model's probability
  allows, so the reply follows the draft head a little more than the model.
- **The gain shrinks under load.** One request decodes 24 to 37% faster, but 15 requests at once only 4%, because a
  full pass reads most of the experts anyway.
- **Its conversations keep their own cache.** An ultrafast reply is computed with fewer experts, so its cached states
  are kept apart from the exact id's. An ultrafast conversation never resumes from an exact one's cached state, or the
  other way round, and switching ids in the middle of a conversation prefills it again.

## Measured

On one DGX Spark with this branch's patches 0002 to 0030, 15 lanes, fp8 keys and NVFP4 values, the distilled draft
head (`MTP_DISTILLED=1`), the long-context draft guide (`TF_FLASHNEXT_MTP_QSA_GUIDE=1`) and the French and German draft
list. The speed table is in the [README](../README.md#ultrafast-ids).

- The exact ids gave the same 6 greedy replies as a build without the patch, alone and in two rounds of all 6 at once
  beside three ultrafast streams. `tools/exact.py` passed and the 27 swarm replies stayed identical.
- The ultrafast ids gave the same replies on every run alone.
- On an RTX 3090, the kernel that builds the shared set leaves every unmarked row's experts and weights bit for bit,
  and gives the same bytes on every run (`zig build route-budget` in the engine). It takes about 30 µs a layer for 4 to
  8 rows.

## Settings

All of them apply to ultrafast requests only. The defaults are the ultrafast profile of
[MiaAI-Lab#96](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/pull/96).

| Setting | Default | What it does |
| --- | --- | --- |
| `TENSORFOLD_ULTRAFAST_IDS` | off | The ultrafast ids, as `id=base` entries. |
| `TF_FLASHNEXT_ULTRAFAST_MOE_BUDGET` | `18` | The size the shared set grows to, when the exact rows' experts and each token's best leave room. `0` gives every ultrafast token its own 10 best. |
| `TF_FLASHNEXT_ULTRAFAST_MOE_BUDGET_MAX` | `64` | The most the set grows to, by 2 a row past 9 ultrafast rows. |
| `TF_FLASHNEXT_ULTRAFAST_MOE_KEEP` | `4` | Each token's best experts, always in the set. |
| `TF_FLASHNEXT_ULTRAFAST_MOE_PARSEVAL` | `1` | `1` weighs a token's kept experts over its full top-10 mass, `0` over the mass it kept. |
| `TF_FLASHNEXT_ULTRAFAST_ACCEPT_TOPK` | `3` | How high a greedy draft must rank to be kept. `1` keeps only the best. |
| `TF_FLASHNEXT_ULTRAFAST_ACCEPT_MARGIN` | `2` | How many logits under the best a kept greedy draft may be. |
| `TF_FLASHNEXT_ULTRAFAST_ACCEPT_SOFT` | `0.35` | A sampled draft is kept with e^soft times its probability. `0` samples exactly. |
| `TF_FLASHNEXT_ULTRAFAST_DRAFTS` | `8` | Drafts in a row, 1 to 15. |
| `TF_FLASHNEXT_ULTRAFAST_CONFIDENCE` | `-0.1` | The chain's stop rule, like `TF_FLASHNEXT_CONFIDENCE`. |

Setting `_MOE_BUDGET=0`, `_ACCEPT_TOPK=1` and `_ACCEPT_SOFT=0` leaves only the deeper drafts, which keep replies exact.
