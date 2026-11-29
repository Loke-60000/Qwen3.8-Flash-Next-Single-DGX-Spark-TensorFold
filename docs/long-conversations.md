# Long conversations

A conversation's next turn resumes from a kept state of its earlier turns, so only the new part is prefilled. Four
layers keep those states. Their settings are in [docs/configuration.md](configuration.md), and the timings are in the
[README](../README.md#long-prompts-and-conversations).

## Shared pages

With `TF_FLASHNEXT_KV_PAGES` set, `TF_KV_SHARE` (patch `0018`, 12 by default) keeps a state's full-attention rows on the
pool's pages instead of in a copy. Requests whose prompts start the same read the same pages, and when several start
together the first prefills the shared start while the others wait for its pages. A resume copies only the 110 MiB of
DeltaNet state and goes on from the last 256-token page edge, so a turn prefills up to 255 more tokens than with the copy
cache. `TF_KV_SHARE=0` brings the copy cache back.

## Prompt cache

`PROMPT_CACHE_GIB` caps the memory for whole states of recent conversations, at about 16 KiB a token. The engine
gives the cache at most half of the memory that's free once the page pool is taken. With pages, the pool takes its
room at start and the cache fills as it's used, so set this and `TENSORFOLD_MEMORY_RESERVE_GIB` together for the
memory you can give. With shared pages, the cache pays for the kept states' 110 MiB recurrent parts and the rest of it
becomes pool pages.

## Partial keep

This is for the copy cache (`TF_KV_SHARE=0`). Upstream keeps nothing of a prompt when all its states are bigger than the cache. With
`TENSORFOLD_PROMPT_CACHE_PARTIAL=1` (patch `0013`, on by default), the engine keeps the furthest state that fits beside
the pass's other states, ending on a 256-token block edge. The next turn prefills only the rest.

## Disk tier

`SPILL_GIB` turns on TensorFold's own disk tier (`--spill-gib`) under `SPILL_DIR`. A state pushed out of memory goes to
the SSD and is read back when its conversation returns, token for token the same as a fresh prompt pass.

It's built to spare the SSD:

- It writes only states pushed out of memory, and states still in memory at a planned stop.
- With `TENSORFOLD_ROWS_RETURNING=1` (patch `0018`, shared pages), it writes only states whose conversation came back:
  a pass that resumed a kept state, or a prompt that begins like a state evicted without a write. A one-off prompt
  never reaches the disk, and a conversation that returns after its first state was dropped prefills once more.
- Rows that several states share are written once.
- States under `TENSORFOLD_ROWS_MIN_TOKENS` (16,384, patch `0012`) stay off the disk, because prefilling them costs less than
  writing their ~110 MiB of DeltaNet state.
- It stops writing at `SPILL_DAILY_GIB` (24 GiB a day) and always leaves `SPILL_MIN_FREE_GIB` (200 GiB) free.

It reads a state back only when that's faster than prefilling it, and checks every piece against its hash.

`TENSORFOLD_ROWS_SYNC=1` writes a block or a 16 MiB piece at a time straight from the kept state, with no staged copy in
memory. The cost is that an eviction writes on the engine thread, which takes about 1 to 3 s for a 1.6 GiB state.
