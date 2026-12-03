# Changelog

Newest first. This recipe serves one DGX Spark. The image is `tensorfold-qwen38:v1.3.7-b336654`, built by
`scripts/prepare.sh` from TensorFold v1.3.7 (`b3366549`) plus `patches/`: MiaAI-Lab's 0002 to 0005 and the lab's 0006 to 0030.

## Unreleased

**2026-12-03: ultrafast ids and the distilled draft head (`0029`, `0030`, `MTP_DISTILLED`).** From Alexander Wennerstrøm's
[MiaAI-Lab#96](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/pull/96), ported to v1.3.7. All
off by default. Measured on one DGX Spark with the lab's settings (15 lanes, fp8 keys and NVFP4 values, the French and
German draft list), decode tok/s at 512 tokens, the median of three:
- `0030`: `TENSORFOLD_ULTRAFAST_IDS=<id>=<base>` serves a second id for a model or an identity that is faster and not
  exact. Its verify rows share a set of 18 experts, a draft close to the best is kept, and its chains run 8 deep. The
  PR turned these on for the whole server; here they apply per request. The stock id and an abliterated identity gave
  the same 6 replies as the build before, alone and in two rounds of all 6 at once beside three ultrafast streams, and the swarm
  comparison stayed 27 of 27 identical. Ultrafast replies were the same on every run and passed `toolcheck.py` 3/3.

  | id | code | prose | French | 4 streams, total |
  | --- | ---: | ---: | ---: | ---: |
  | exact | 82.4 | 42.0 | 45.4 | 123.6 |
  | ultrafast | 113.4 | 55.5 | 56.9 | 146.0 |
  | exact, `MTP_DISTILLED=1` and the guide | 82.4 | 46.1 | 47.9 | 133.8 |
  | ultrafast, `MTP_DISTILLED=1` and the guide | 126.0 | 63.0 | 59.8 | 157.5 |

- `MTP_DISTILLED=1`: prestonlogan's distilled MTP draft head in place of NVIDIA's (~1.2 GB, pinned and SHA-256 checked;
  `prepare.sh` converted it in 40 s). Drafts are checked, so the exact ids' replies stayed the same, with the guide on as well.
- `0029`: `TF_FLASHNEXT_MTP_QSA_GUIDE=1`, drafts past 64K tokens read the key blocks the model's layer 43 picked. An
  80K-token needle was found with it on, exact and ultrafast.
- The README's speed cards and tables were measured again on this build with `MTP_DISTILLED=1` and the guide on, and a
  new card puts the ultrafast ids beside the exact ones: prose at 15 requests at once gives 406.3 tok/s total exact and
  421.4 ultrafast, and one request writes code at 77.4 tok/s exact and 104.4 ultrafast. The next-turn card keeps the
  run of 2026-11-29, which read its state back from disk.

**2026-11-29: write-behind, compression, turns and an exact prefill tile (`0021` to `0028`).** All new settings are off by
default; replies are the same with each of them on. Measured on one DGX Spark:
- `0021`: admission and eviction count the same pool pages, so a request is never admitted and then refused for memory.
- `0022`, `0025`: `TENSORFOLD_ROWS_ASYNC=1` writes an evicted state behind the decoding streams instead of pausing every
  stream for 1 to 3 s. A 45K-token state went out while serving went on; a conversation that came back during its write
  waited 166 ms, then read its 45,568 tokens back. The swarm comparison stays 27 of 27 identical.
- `0023`: `TENSORFOLD_ROWS_COMPRESS=1` packs disk-tier files without loss, 1.43x smaller on bf16 rows, at 0.9 s per GiB
  to pack and 2.3 s per GiB to unpack on one core. With `ROWS_KEY_FILE` as well, none of 180 files written held the
  prompt's token ids, and the reply after reading back was the same.
- `0024`: `TENSORFOLD_ROWS_RETURNING` now also applies with `TF_KV_SHARE=0`.
- `0026`: `TENSORFOLD_PREEMPT_TURN=1024`. 30 requests at once on one 15K-token prompt, 3,072 tokens each, on 15 lanes:
  the median wait for a first token fell from 166 s to 87 s and the longest from 367 s to 164 s, with all 30 replies
  identical to a run without turns. 59 parks wrote 7.4 GiB; throughput was 6.5% lower (162 against 173 tok/s).
- `0027`: `TF_FLASHNEXT_PROMPT_MX_EXACT=1` keeps the exact kernels' bits (checked on 397 million outputs) and prefilled
  62,911 tokens at 2,244 tok/s against 2,160 with the exact kernels; the relaxed tile gives 2,361 but is not exact.
- `0028`: a finished request gives its pages back in constant time each (25,003 pages took over a second before), the
  disk tier reads a portable clock, and the server test goldens list the identities capability.
- Published as `ghcr.io/loke-60000/qwen3.8-flash-next-single-dgx-spark-tensorfold:v1.3.7-b336654-c407a32381c1`
  (`sha256:abbf5135…`), pinned by digest in `scripts/config.sh`.
- The README's speed cards and tables were measured again on this build (patches 0002 to 0028). Prose at 15 requests at
  once gives 395.3 tok/s total (372.8 before) and a first token in 479 ms (1,162 before). Prefill is 4 to 5% faster at
  every length, with 2,274 tok/s at 126K tokens. Decode of one request is 2 to 6% slower, with 84 tok/s on one coding
  request (86.3 before) and 236 to 240 tok/s on a code edit (244 to 248 before). That drop is not the build: the same
  evening the v1.2.7 image behind the old cards decoded one request just as slowly, right after several image builds had
  emptied the page cache that the n-gram tables are read through. 14 sub-agents on one system prompt all
  reply in 15.1 s (19.7 before). Decision times are within 4% of before. The next-turn card and the swarm rows without
  shared pages were not measured again.

**2026-11-29: TensorFold v1.3.7 (`b3366549`), with the patches replayed on it and two new ones (`0019`, `0020`).**
- `0001` (NVIDIA's quantized vision tower) is gone: v1.3.7 ships the same decoder and tests. `0002` to `0018` are the
  commits of [Lokinfer](https://github.com/Loke-60000/lokinfer/tree/main-gl) `main-gl` on v1.3.7, and `0018` now also
  carries two fixes: a chat shorter than one page resumes its history again under `TF_KV_SHARE` (15 short requests at
  once: 466 ms to the first token instead of 1,162), and admission counts only the pages eviction can free.
- `0019` documents the patches' settings, so TensorFold's environment-names check passes. `0020` adds
  `TENSORFOLD_ROWS_KEY_FILE`: the disk tier's files are encrypted with AES-256-GCM. `ROWS_KEY_FILE` in `.env` points at
  a key file outside `SPILL_DIR`; `start.sh` mounts it read-only.
- v1.3.7's own defaults now match two of this recipe's settings: `TF_FLASHNEXT_CHUNK=3072` and the 4-bit draft head.
  Grammar library from the v1.3.7 release archive (SHA-256 `9487e83d…`).
- Checked on the Spark with an image of the same tree: 27 of 27 replies identical to the v1.2.7 build's, `exact.py`
  (also with a 3k pad) and `toolcheck.py` pass, the swarm comparison matches, and with a key none of the 180 disk files
  written holds the prompt's token run (1 file does without a key). Applying `patches/` to `b3366549` gives the tested
  engine tree.
- Published as `ghcr.io/loke-60000/qwen3.8-flash-next-single-dgx-spark-tensorfold:v1.3.7-b336654-d7f5229af8b5`
  (`sha256:80fa8b9b…`), pinned by digest in `scripts/config.sh`.

**2026-11-29: `TENSORFOLD_ROWS_RETURNING=1` spares the SSD (`0018`).** With shared pages, the disk tier wrote every
evicted state of 16K tokens or more, so one run of long one-off prompts spent 23.4 GiB of the day's 24 GiB budget.
With the switch on, it writes only states whose conversation came back, states a later prompt resumed and shared system
cuts, and the budget goes to the conversations that return. It is off by default, like the disk tier itself; the
README and README-agents.md say how to turn both on for faster long conversations.

**2026-11-28: concurrent requests run together again with shared pages (`0018`).** Kept states hold pool pages,
and a freed page went back on top of the free stack, so a stream's recurrent run went straight to the next kept state.
Once kept states sat across the top of the pool, no new stream found a run free: 15 requests with one short prompt ran
one at a time (median first token 35 s) and each was requeued for memory until another ended. Pages now go out lowest
first, so runs stay whole at the top, and a stream that finds no run evicts idle kept states until one is free. With
182K and 115K-token states on the pool, 15 requests decode 365.8 tok/s together; `exact.py`, `toolcheck.py` and the
27 swarm replies are unchanged.

**2026-11-28: kept prompt states share the page pool (`0018`).** Flash Next kept each prompt state as a whole copy, so
sub-agents that started together with one system prompt each prefilled it. With `TF_FLASHNEXT_KV_PAGES` set,
`TF_KV_SHARE=12` (the new default) keeps a state's rows on the pool's pages. Requests with the same prompt start share
them, the first prefills it while the others wait for its pages, and a resume copies only the 110 MiB recurrent state.
The disk tier writes and reads these states too. 14 agents with one 11.8K-token system prompt (`tools/swarm_bench.py`)
took 16.9 s instead of 81.3 and prefilled 12,397 tokens instead of 165,289, and a 182K conversation's next turn takes
0.22 s. Both settings give the same 27 replies, and `exact.py`, `toolcheck.py` and `disk_check.py` pass.
`TF_FLASHNEXT_ENGINE_PAGED=1` (off by default) also turns the engine's own 4 GiB window into pool pages.

**2026-11-26: a decision's questions read their shared input once (`0017`).** Each question used to prefill the whole
input again (0.83 s a question on a 1,809-token input). The questions' common prompt start is now fed once, its caches
kept, and each question read from a copy: 1 / 4 / 8 questions take 0.92 / 1.22 / 1.61 s instead of 0.85 / 3.34 / 6.67,
with the same probabilities; a request decoding beside back-to-back decisions keeps 72.5 of 75.8 tok/s; `exact.py` passes.

**2026-11-26: decision model ids (`0015`, `0016`).** TensorFold v1.2.7 already served `/v1/decisions` and `/v1/systemone`
on Flash Next through its score hook, but a score ran whole on the engine thread (a request decoding 77.6 tok/s fell to
6.6 beside back-to-back 1,773-token decisions), read only the stock model, and had no model id of its own. `0015` takes
a score in steps between rounds (`TENSORFOLD_DECISION_ROWS` rows, `TENSORFOLD_DECISION_SHARE` of the time while others
decode, whole when idle, `TENSORFOLD_DECISION_MAX_TOKENS` cap) through an identity (`Engine.scoreAs`); `0016` adds
`TENSORFOLD_DECISION_IDS` (`id=base`, listed in `/v1/models`, refused on text routes). Measured with
`tools/decision_bench.py`: 75.7 tok/s alone, 72.4 beside decisions (20.9 with steps and no time share); decisions on the
stock id give the same probabilities as before; a skuld id gives its own; `exact.py` passes.

**2026-11-26: French and German replies draft from their own tokens (`0014`, `DRAFT_VOCAB`).** TensorFold's built-in
draft list (79,591 ids) covers all of an English or code sample's tokens but 78.7% of a French one, 70% of German, 34.9% of
Japanese and 27.5% of Arabic; the model's own French and German output had 16.5% of its tokens outside it. `0014` adds
`TF_FLASHNEXT_DRAFT_VOCAB` (unset: built-in, `all`, or an id file; the startup line names the count; `headBytes` counts the
chosen rows) and the recipe's `DRAFT_VOCAB` mounts a list file. A/B on image `uf-0014` (`tools/vocab_bench.py`, decode tok/s
and draft acceptance): built-in 35.6 / 37.0 / 47.4 / 75.1 (French / German / English / code; acceptance 43 / 42 / 50 / 73%);
a 2,247-id French and German addition 37.9 / 40.4 / 47.3 / 75.0; MiaAI-Lab's fr and de lists (99,865 ids) 39.1 / 43.8 / 46.7
/ 74.3 (acceptance 51 / 51 / 50 / 73%); every id 37.6 / 41.0 / 44.4 / 68.7. The lab serves MiaAI-Lab's lists plus the 47
ids they lacked (`scripts/draft-vocab-fr-de.txt`). `exact.py` passes on each. Host test: `test-flashnext-draft-vocab-host`.

**2026-11-26: `restart.sh` and `recover.sh` left the repository.** They paused one host's own services around a restart, so
they stay local to that host. `./start.sh restart` restarts the server.

**2026-11-26: long conversations resume from the prompt cache, its disk tier, or the furthest state the cache holds (`0012`, `0013`).**
Over 72 hours of the lab's traffic (1,255 requests), 86% of the engine's busy time was prefill (17.9 h against 2.8 h of decode) and only
36% of prompt tokens came from the cache: `kept nothing at 135322 tokens: 2199 MiB passes the 2110 MiB budget`, so every turn of a 160k
to 230k-token agent session prefilled from its first token (about 105 s). Changes, none of which change a reply:
- `PROMPT_CACHE_GIB=8` (3.5 to 4 GiB after the engine's halving): a 122k-token session's next turns took 0.31 s to the first token
  instead of 58.9 s, `cached` 122,665 of 122,692. Not kept: with the Spark's other services up, a full cache beside one 190k-token
  stream took free memory to 4.7 to 6.7 GiB, under memguard's 7 GiB floor, and on one run memguard restarted the container, which then
  could not start beside those services (`--parallel 15 needs 6.50 GiB ... leaves 0.00 GiB`) until `restart.sh` paused them. The lab
  stays at `PROMPT_CACHE_GIB=4` (2.1 GiB); with `0013` a 189k-token session's next turn resumes at 122,368 (37 s instead of 93 s).
- `0013`, `TENSORFOLD_PROMPT_CACHE_PARTIAL=1` (registry switch, off upstream, on in `scripts/config.sh`): a prompt whose every mark passes
  the budget keeps the furthest state the budget holds beside the pass's other marks, and a guarded reservation makes room for it in the
  endpoint's place. A 239,722-token session's next turns resumed at 222,976: 17 s to the first token instead of 118 s. Tests: two in
  `prompt_cache_rewind_test.zig`, two in `prompt_cache_queue_room_test.zig` (the guarded one fails without the reservation change), the
  environment test's exact-0-or-1 cases.
- `SPILL_GIB` (new, `start.sh` and `scripts/config.sh`): TensorFold's `--spill-gib` disk tier under `SPILL_DIR`, with
  `--learn-daily-gib $SPILL_DAILY_GIB` (24) and `--learn-min-free-gib $SPILL_MIN_FREE_GIB` (200), `TENSORFOLD_ROWS_SYNC=1` (pieces written
  from the kept state, no staged copy: the Spark's free memory was already dipping under memguard's 7 GiB floor) and
  `TENSORFOLD_ROWS_MIN_TOKENS=16384` from `0012` (test: `rows_spill_test.zig`). Checked with `tools/disk_check.py` (new): a 48,422-token
  prompt pushed out by two 97,922-token ones came back from disk in 3.6 s instead of 22.7 s with the same reply byte for byte (858 MiB
  read in 271 ms); that test wrote 3.1 GB. SMART before: 0% used, 12.9 TB written.
- Checked on the new image: `exact.py --pad 3000` and `exact.py` (543 and 552 drafts accepted), `toolcheck.py` 3/3; host suites
  `test-rows-host`, `test-prompt-cache-host`, `test-profile`, `test-environment-host`, `test-env-defaults-host`.
- `tools/session_bench.py` (a growing session's time to first token and cached count) and `tools/depth_bench.py` (decode against
  context depth) are new too.
- Measured and not ported from prestonlogan's Hibana recipe: its long-context draft attention (decode here is 80.3 / 79.6 / 76.8 / 70.8
  tok/s at 0 / 32k / 101k / 204k tokens of context, greedy code, one stream: the MTP head already attends sparsely past 2,048 keys) and its
  draft vocabulary shortlist (TensorFold drafts from a built-in 79,591-token list already).

**2026-11-19: TensorFold v1.2.7 and MiaAI-Lab's series (video, PDF, harden), with the lab's patches carried as `0006` to `0011`.**
MiaAI-Lab's `main` merged into the lab branch. The lab's `0018` to `0020` (identities) went onto v1.2.7 by three-way merge; the paged fp8
cache that MiaAI-Lab's v1.2.7 `0003` leaves out (it refuses `TF_FLASHNEXT_KV_PAGES` with fp8), the MTP head's bf16 cache on pages and the
NVFP4 rows were ported onto Mia's kernels and glue (`0009` to `0011`); the old `0023` is in v1.2.7 (TensorFold #2244). The series applied to
`TF_REF` reproduces the ported tree byte for byte. Checks on the Spark: `tf-cuda-test flashnext-kv8` and `flashnext-kv4` (writes equal the
format's model byte for byte; contiguous, paged, one-launch lanes and the head's bf16 page share equal the reference), `flashnext-pages`
(67 PASS), `flashnext-attn`, `flashnext-attn-lanes`; served: `exact.py` at pad 0, 1k and 3k, toolcheck 3/3, `verify_ablate.py`, 15 concurrent
2.4k-token prompts and 14 beside a 120k-token one, a video (two colours named) and a PDF (its word read). The image is MiaAI-Lab's Dockerfile
with the engine stage built outside it. Prefill is 8% behind the v1.2.2 lab build at 16k and 63k (the retired prefill patches; MiaAI-Lab
measures v1.2.7 behind v1.1.4 too), decode is level at 1 to 8 streams, 3 to 16% ahead at 12 and 9 to 13% behind at 15, and the first token
comes 8 to 15% sooner; see "This fork" in `README-upstream.md`.

**2026-11-18: `scripts/harden.sh` (new) cuts the NGC base's unused ballast into its own image tag, opt-in.**
[issue #77](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/issues/77) by
[MimiTechAi](https://github.com/MimiTechAi) reported 28 CRITICAL and 628 HIGH from a scan of the image and brought a
hardening layer. `scripts/harden.sh` takes their cuts that hold on the current image — `linux-libc-dev`, the Nsight
profilers (dpkg packages and the copies under `/usr/local/cuda-*`), Debian's `python3-pip` and `python3-setuptools` with
their vendored `urllib3`/`msgpack` — and their `python3-yaml` restoration, which `apt-get autoremove` otherwise takes and
the container-side checkpoint download needs. It is a separate tag
(`tensorfold-qwen38:<tag>-hardened-<hash>`) built over `$IMAGE`: `prepare.sh`, `start.sh`, `image_hash()` and the
published tag are untouched, and you opt in by pointing `IMAGE` at it. Two of their steps stay off by default because
both trade reproducibility for CVE counts: `APT_UPGRADE=1` runs the `apt-get upgrade`, and `PIP_UPGRADE="urllib3==2.8.0
..."` installs only versions you name — the script pins no versions of its own, and the `26.07-py3` base already carries
none of the jupyter/wandb/flash_attn ballast they purged. `pip` stays in the image (only Debian's copies go; the NGC
`/usr/local/bin/pip` remains). No scanner is installed here, so the counts are the reporter's and unverified against
`v1.2.7-93a2e93`; what the script guarantees instead is a gate — the tag survives only if `tensorfold-native --help` and
`serve --help` still run, the decoders are still where the engine looks, and `yaml, requests, filelock, fsspec, packaging,
huggingface_hub` and `hf` still import for the download path. Run here: the hardened tag built over
`tensorfold-qwen38:v1.2.7-93a2e93` and passed that gate; the image does not shrink (whiteouts, not smaller layers).
Test: `tools/test_harden_recipe.py` (offline).
**2026-11-18: `VIDEO=1` (new, off by default) serves video parts; the image builds `libtfvideo` over a pinned FFmpeg.**
The Flash Next CUDA engine had no video path: `cuda_images.zig` prepared no frames and `vision/qwen_cuda_media.zig`
refused a video token, while the server, the sampler (`zig/src/core/qwen_vl/video.zig`, 2 frames a second, two frames a
group) and the Triton host already had one. `patches/0005-flashnext-cuda-video.patch` is
[chai-md](https://github.com/chai-md)'s [#90](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/pull/90)
re-based onto v1.2.7 by MiaAI-Lab (v1.2.7 added `prep_paged`/`pool_paged` to the tower's fields, so the patch had to be
re-split); it offers the template's `<|video_pad|>` groups and lets the media plan read a group of video rows beside
image rows. `prepare.sh` builds the decoder the way TensorFold does: FFmpeg 9.0.2 — the release its
`tools/zig/build_ffmpeg.sh` pins, fetched and `sha256sum`-checked against that same hash — then `zig build video`, and
installs `libtfvideo.so` in `/opt/tensorfold/libexec/tfvideo`, off every path the server probes, so `VIDEO=0` (the
default) cannot reach FFmpeg at all; `VIDEO=1` puts that directory on the loader's path and passes
`--vision-video-tokens` (it refuses `VIDEO=1` with `VISION=0`). The FFmpeg version and hash join `image_hash()`, and the
image carries FFmpeg's LGPL-2.1 license and the static archives it was linked from. A clip's frame groups count against
the same 50-group, 16,384-row budget as images, so the defaults hold roughly 50 seconds of footage a request. Verified
here: the patch compiles (`zig build check-native-cuda-host`, zig 0.17.0, the real CUDA server without kernels), FFmpeg
9.0.2 and `libtfvideo.so` build on this Spark. Not run here: `scripts/prepare.sh`'s image rebuild and a live video
request (`tools/visioncheck.py` covers images only). Test: `tools/test_video_input.py` (offline).
**2026-11-18: `PDF=1` (new, off by default) serves PDF document parts; the image carries a checksummed PDFium.**
TensorFold v1.2.7 already reads PDF parts in the server (`zig/src/server/pdf.zig`, `pdf_worker.zig`): Anthropic's
`{"type": "document"}`, OpenAI's `file` / `input_file`, and an `image_url` carrying a `data:application/pdf;base64,` URL,
refused unless the server was started with `--vision --vision-pdf`. Two pieces were missing on the recipe side, so
`prepare.sh` now takes `libpdfium.so` out of the pinned pypdfium2 aarch64 wheel (5.14.0, SHA-256 `f1b696e6…`, checked
with `sha256sum -c` before anything reads the wheel, ~8 MB in the image), sets `TENSORFOLD_LIBPDFIUM` to it, and
`start.sh` passes `--vision-pdf` when `PDF=1` (it refuses `PDF=1` with `VISION=0`, which the engine would refuse too).
The pin is part of `image_hash()`, so changing the wheel builds a new image tag; nothing about `PDF=0` reads PDFium, and
the engine's own caps stay in force (32 MiB a document, 16 pages, `TENSORFOLD_MAX_PDF_PAGES` to lower the count, the
pages sharing the request's image budget). Asked for by [joernchen](https://github.com/joernchen) (#88), whose engine
patch v1.2.7 supersedes. Test: `tools/test_pdf_input.py` (offline; runs `start.sh`'s own PDF lines against a stub `die`).
Not run here: `scripts/prepare.sh` (no image rebuild on this box) and a live PDF request.
**2026-11-18: the README says what this build serves: the window and video (#89).** The Configuration table and the
`KV and memory` section still offered `CONTEXT=1048576` with "YaRN factor 4", which `start.sh:39` refuses: the Flash
Next CUDA family of v1.2.7 refuses a scaled rope (`families/flashnext/cuda_config.zig:189`), so 262,144 is the
maximum window here, not a default. The `start.sh` usage header's `CONTEXT=1048576` example is replaced by a shorter
window, and the 1,048,576-token figures stay as the memory arithmetic they are. Reported by [hwstealer](https://github.com/hwstealer) (#89).

The vision section also promised what the CUDA engine does not do. It listed MP4, WebM, MOV and MKV "anything FFmpeg
decodes", up to 4 videos a request and an hour of footage, and quoted a 30-second video timing; the Flash Next family
has no video path (`families/flashnext/cuda_images.zig` prepares no frames, `vision/qwen_cuda_media.zig` refuses a
video token), so a `video_url` part is refused with `content parts must be text or image_url; audio and video inputs
are unsupported`, and no `libtfvideo` is built into the image (`scripts/prepare.sh` builds `fatbins native`). The
section now says that, keeps `MAX_VIDEOS` and `TENSORFOLD_VIDEO_TOKENS` as settings that bind nothing here, and points
at #90 for the patch that would add video. The same paragraph described image decoding as a Python helper with Pillow
and PyAV; on this engine the decode is in the binary, over the pinned libjpeg-turbo and libwebp. Test:
`tools/test_readme_claims.py`, which reads the cap out of `start.sh` and fails when the docs offer a window above it,
promise a YaRN this engine lacks, or describe video input this build refuses.

**2026-11-13: patch `0004`, the MXFP8 prompt tile, ported to v1.2.7: prefill +7 to +9%, a 200k prompt in 95.7 s.**

- `0004-prompt-mxfp8-tile` brings back the v1.1.4 series' relaxed MXFP8 prompt tile (`0006`, with `0015`'s two stages and two blocks an SM): in prompt
  passes, the MXFP8 projections 1,024 columns or wider (DeltaNet and attention inputs, the attention and DeltaNet outputs) run on a 128 x 128 tile that
  folds each 32-input block scale into the weights in bf16 (exact: a power-of-two multiply), so one fp32 mma chain covers K. Calls of 128 rows or fewer
  take a 64 x 64 form of it (new here: the 128 x 128 tile cost 4 to 17 ms of first-token time on short prompts); each output's chain is the same in both,
  so the bytes are. Decode rounds, verify windows and the MTP head keep the exact kernels. `TF_FLASHNEXT_PROMPT_MX128=0` turns it off; the setting is
  part of the disk tier's key.
- Prompt rows are no longer the exact kernels' bits, but within their rounding bound, and a row's bytes do not depend on its chunk, its tile or the
  other rows of its call, so replies stay independent of drafting and of what else runs (`exact.py` passes).
- Not ported from `0006`, `0014`, `0015`: v1.2.7 already has the rest in its own form (the writeback and normalize in one launch, `fn_hc_normalize_cols`,
  `fn_hc_dense_mix8`, the shared expert's down projection straight into its slot, no `y` clear on one rank), and the fused HC2 read-out would save
  about 1%. The drain between prompt chunks and 768-row head pieces were ported and measured at +0.5%, then dropped (the head pieces needed a
  scratch cap they did not have: 1,536-row pieces overran `part` and failed the stream).
- Checked: `tf-cuda-test qmmf-prompt-mx` (new) on the GB10: at the DeltaNet input, attention input, mixer output and a partial-tile shape, the tile's
  fp32 rows are within the FP64 bound (2% of it used), each row's bytes are equal at 1 / 40 / 77 / 128 / 300 / 3,072 rows, five rows off the tile grid,
  and in both forms; bf16 out is the fp32 sum rounded once. At 3,072 rows: 80 to 81 TF against the exact lane's 49 to 59 (1.4x to 1.65x); at 16 to 128
  rows the 64 x 64 form runs as fast as the exact lane. `zig build test-cuda-host` passes (with the disk-key and form tests extended); the image builds;
  served with the defaults: `exact.py --pad 3000` (551 drafts accepted) and `exact.py` (557), `toolcheck.py` 3/3, `visioncheck.py`, `prompt_reuse.py
  30000` (worst 99.3%), `context_boundary.py --context 262144` (16 checks), a 199,730-token needle (prefill 95.7 s against 110.9 s without the patch and
  100.7 s on the v1.1.4 build).
- A/B with `tools/bench_streams.py` (same image, `TF_FLASHNEXT_PROMPT_MX128=0` against the default): prefill at 4k / 31k / 126k tokens 2,151 / 2,266 /
  2,151 against 2,303 / 2,443 / 2,293 tok/s (+7% / +8% / +7%; the three-patch build measured 2,143 / 2,252 / 2,140). Against the v1.1.4 build
  (2,329 / 2,566 / 2,397) prefill is now 1% / 5% / 4% behind. Decode and first-token time are unchanged (5 streams: prose 224.1 / 229.5 tok/s, code
  201.6 / 199.5, TTFT 183 / 184 ms).

**2026-11-12: TensorFold v1.1.4 to v1.2.7 (`93a2e93e`, 3,452 commits). Three patches instead of seventeen.**

- Triage of the v1.1.4 series against v1.2.7: on v1.2.7 only `0001` and `0002` applied; `0003` to `0017` did not. Most of what they did is now
  TensorFold's own code, so they are retired, and `scripts/config.sh` sets v1.2.7's switches for them instead:
  - in v1.2.7 and on by default: sampled streams in the batched head (`0007`, `TF_FLASHNEXT_SAMPLED_HEADS`), GPU top-k candidates of a sampled draw
    (`0008`, `TF_FLASHNEXT_GPU_TOPK`), the n-gram rows of a shared pass's lanes gathered on a thread (`0010`), pending DeltaNet rows (`0012`,
    `TF_FLASHNEXT_KEEP_LATE`), the `pread` n-gram reader (`0013`, `TF_FLASHNEXT_PLE_IO`), the shared expert on a side stream and lane-batched DeltaNet
    (`0016`, `TF_FLASHNEXT_SHARED_SIDE`, `TF_FLASHNEXT_GDN_LANES`) and the running-product stop rule (`0017`, `TF_FLASHNEXT_CONFIDENCE=-0.4`);
  - in v1.2.7 as opt-ins, turned on here: the K32 prompt expert staging TensorFold adapted from our `0014` (`TF_FLASHNEXT_PROMPT_EXPERT_TILE=2`), the
    next chunk's n-gram read-ahead (`TF_FLASHNEXT_WARM_AHEAD=1`), the product rule beside other streams (`TF_FLASHNEXT_SHARED_DRAFTS=0`, which `0017`
    did up to 5 streams), and the 4-bit draft head that `0005` made the default (`TF_FLASHNEXT_DRAFT_HEAD=affine4`);
  - not carried: the round-cost model (`0009`, it was off), the host draw threads (`0011`), the draft-token read-ahead and chunk tail rule (`0013`), and
    the MX128 MXFP8 prompt tile and fused HC2 prompt path (`0006`, `0014`, `0015`; v1.2.7 has its own prompt work). Whether any of these still matters is
    for the v1.2.7 measurement below to show.
- `0003` (`--kv-cache fp8`) rebased onto v1.2.7, with the old `0005` folded in (the fp8 reader's register prefetch and the bf16 MTP head cache). v1.2.7's
  attention gained page tables (`TF_FLASHNEXT_KV_PAGES`), per-rank heads and one-launch lane attention; fp8 rows stay contiguous and one-rank, so
  `--kv-cache fp8` is refused with `--tp`, `--slide`, a captured kernel set or `TF_FLASHNEXT_KV_PAGES`, shared rounds attend lane by lane under it, the
  reused lane buffers (`TF_FLASHNEXT_LANE_PARTS`) and in-pass prompt-cache marks size their rows by the format, and fp8 states stay off the disk tier
  (`--learn-conversations` keeps bf16 states only). `0001` and `0002` are unchanged.
- `libtfgrammar.so` comes from the v1.2.7 release archive (SHA-256 `250b7cd3…`, the release's own `.sha256`). No image of this patch set is published yet,
  so `scripts/prepare.sh` builds it; the v1.1.4 image stays in the registry.
- `TF_FLASHNEXT_CHUNK=3072` is now set in `config.sh` (v1.2.7's default is 1,536; the v1.1.4 build's patch 0006 used 3,072): about 4% faster prefill.
- **API change from v1.2.7:** a nonzero `presence_penalty` or `frequency_penalty` is refused with HTTP 400 for Flash Next (v1.1.4 accepted and ignored them).
- Checked: the three patches apply to v1.2.7 and give the tested tree; `zig build test-cuda-host` passes on it as on stock v1.2.7 (new host tests for the fp8
  state, draft and stream sizes, format refusals on restore and the head-cache rule); the image builds; on the GB10 `tf-cuda-test flashnext-kv8`,
  `flashnext-attn`, `flashnext-pages` and `flashnext-attn-lanes` pass (fp8 reads byte-equal to the bf16 kernels on the dequantized rows; the paged and
  one-launch bf16 paths unchanged). Served, with the defaults (5 x 262,144, fp8 KV, vision on; the engine admits 5 streams of 4.83 GiB): `exact.py --pad 3000`
  (552 drafts accepted), `toolcheck.py` 3/3, `visioncheck.py`, `prompt_reuse.py 30000` (worst 99.3%), a 199,730-token needle (prefill 110.9 s against 100.7 s
  on the v1.1.4 build), `context_boundary.py --context 262144` (16 checks), required / named / Anthropic `any` tool calls and a JSON schema. Not re-run: the
  sampled-exactness check, sparkDash.
- A/B with `tools/bench_streams.py` on the same Spark (greedy, 256 tokens, median of 3), v1.1.4 build against v1.2.7 build at 1,536-row passes: decode prose
  57.8 / 133.4 / 167.9 against 58.5 / 156.1 / 230.1 tok/s at 1 / 3 / 5 streams (+1% / +17% / +37%), code 48.2 / 104.0 / 141.3 against 51.9 / 138.8 / 206.8
  (+8% / +33% / +46%), TTFT at 5 streams 440 / 372 ms against 177 / 173 ms; prefill at 4k / 31k / 126k tokens 2,329 / 2,566 / 2,397 against 2,108 / 2,166 /
  2,047 tok/s (-9% / -16% / -15%). With 3,072-row passes v1.2.7 prefills 2,143 / 2,252 / 2,140 (8-12% behind). `TF_FLASHNEXT_PROMPT_EXPERT_TILE=2` against 0:
  +1% on prefill (noise level). The prefill gap is the v1.1.4 build's MXFP8 prompt kernels (0006, 0014, 0015), not ported.


`0023` backports TensorFold #2244 (v1.2.4) to the v1.2.2 series: the MTP head's grouped pass built each lane without its page table, so
with `TF_FLASHNEXT_KV_PAGES` the streams beside the first read their drafts' caches through a null table and the server died in `draftMany`
(segfault, six concurrent 3k-token prompts). One field, `.pg = d.pg`, as the lone head's pass already had. Image `tensorfold-qwen38:v1.2.2-kv4pg`:
the kv4 fatbins with tensorfold-native rebuilt. Checks on the Spark with `PARALLEL=15`, `TF_FLASHNEXT_KV_PAGES=256`: `exact.py` at pad 0, 1k
and 3k (drafted == serial == concurrent, the same hashes as the unpaged build), toolcheck 3/3, `verify_ablate.py` (an identity against the stock id),
15 concurrent 2.4k-token prompts each reserving 32,768 reply tokens, and 14 of those beside one 120k-token prompt (all served).
Speeds against the unpaged 5-stream build, same harness (`bench_streams.py`, 256 tokens, greedy, median of 3): decode at 1 to 5 streams
within noise (prose 52.8 vs 53.5 at 1, 211.0 vs 213.0 at 5; code 191.0 vs 193.2 at 5), and 8 / 12 / 15 streams now reach 284 / 287 / 376 tok/s
prose and 266 / 300 / 377 code; prefill 2,333 / 2,571 / 2,545 tok/s at 4k / 16k / 63k (was 2,347 / 2,585 / 2,574).
On the Spark the pages are taken at start and the prompt cache fills as it is used, and `restart.sh` measures the room with the small
services paused: the default 3 GiB reserve let a full cache take MemAvailable to 7.3 GiB under load, where memguard acts at 7.
A 6 GiB reserve gives 1,386 pages of 256 rows (about 355k tokens beside the engine's own 262,144 window) and a 5.3 GiB cache; the
stress runs above stayed at 10.7 GiB free or more.

**2026-11-06: opt-in NVFP4 KV cache (patch `0022`, `TF_FLASHNEXT_KV4=values|all` with `KV_DTYPE=fp8`; unset is byte-identical).**
A cache row of 256 values is E2M1 codes (128 bytes), an E4M3 scale per 16 values and a power-of-two fp32 row scale, so a read is an exact bf16
value and the attention sums are the bf16 kernels' on the dequantized rows (`tf-cuda-test flashnext-kv4`: writes equal the CPU model byte for byte,
reads equal the bf16 kernels, contiguous, paged and lanes). Measured on the Spark, 5 x 262,144, the MTP head's cache bf16, `tools/kvq.py` against a
bf16-KV run (22 greedy replies at 0, 32K and 120K tokens of context; needles at 128K and 250K; 20 key lookups at 34K and 136K):

| KV | a stream | prompt cache at start | replies equal to bf16 | needles | lookups | 5 streams prose / code tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bf16 (`PARALLEL=2`) | 7.98 GiB | 10.6 GiB | 22/22 | 3/3 | 20/20 | |
| fp8 | 5.07 GiB | 1.5 to 2.3 GiB | 16/22 | 3/3 | 20/20 | 226.5 / 197.6 |
| fp8 keys, NVFP4 values | 4.41 GiB | 4.7 GiB | 10/22 | 3/3 | 20/20 | 208.3 / 188.9 |
| NVFP4 keys and values | 3.76 GiB | 7.6 GiB | 10/22 | 3/3 | 18/20 | 221.8 / 187.0 |

The replies that differ from bf16 differ in wording; the facts checked (primes, a derivative, a trip time, a syllogism) are right in every run.
One decode run each: the speeds are within the runs' spread of each other. `all` misses lookups at 136K, so `values` is the variant to use
for a larger prompt cache; the fp8 run was against the production server, the others in one test window.

**2026-11-05: TensorFold v1.2.2 (`00e7dddb`), with the patch series re-implemented on it.**

- `TF_REF` is v1.2.2; the image is `tensorfold-qwen38:v1.2.2-00e7ddd`, and `libtfgrammar.so` comes from the v1.2.2 release archive (SHA-256 pinned in `config.sh`). No image of
  this series is published yet: `IMAGE_TAG` and `IMAGE_DIGEST` are empty, and `scripts/prepare.sh` builds locally when the tag of this patch set is not in the registry.
- Removed, now part of v1.2.2: `0007` (sampled streams in the batched MTP head pass, same mechanism and knob) and `0012` (a partly kept window's DeltaNet rows applied at the
  start of the next window, TensorFold #1763). `TF_FLASHNEXT_SAMPLED_HEADS` and `TF_FLASHNEXT_KEEP_LATE` are on by default upstream (anything but `0`); `config.sh` still sets both to 1.
- Re-implemented on v1.2.2's code, with what v1.2.2 has used instead of duplicated:
  - `0003`: v1.2.2 has the `--kv-cache fp8` plumbing but refused it for Flash Next on CUDA. The format and kernels are ported; an fp8 engine loads the fp8 twin of each cache kernel.
  - `0004`: v1.2.2 has the K32 prompt expert tile (from MiaAI-Lab, opt-in); the patch makes it the default at one GPU, from `TF_FLASHNEXT_PROMPT_EXPERT_TILE_ROWS` rows, and refuses
    bad values at load. Passes of 64 rows up to that take v1.2.2's K64 prompt form instead of the decode kernel. `TF_FLASHNEXT_PROMPT_EXPERT_TILE_CFG` is gone.
  - `0005`: the fp8 reader's read-ahead, now also in the paged and lane kernels, and `TF_FLASHNEXT_DRAFT_HEAD=affine4` by default. The head cache moved to `0021`.
  - `0006`: v1.2.2's own vectorised hyper-connection kernels and zero fills replace ours; no drain between prompt chunks, the 128x128 MXFP8 prompt tile and the
    3,072-row chunk (`TF_FLASHNEXT_CHUNK`, upstream 1,536) stay.
  - `0008` to `0011`: unchanged in what they do. `0010` uses v1.2.2's distinct-row gather; `TF_FLASHNEXT_GATHER_LOCK_SCALES` and the join-wait lines of
    `TF_FLASHNEXT_GATHER_LOG` are gone.
  - `0013`: v1.2.2 reads n-gram rows with buffered `pread` by default (`TF_FLASHNEXT_PLE_IO`), through the page cache, where they stay. Our reader still reads them past the page
    cache into a 256 MiB row cache; a `TF_FLASHNEXT_GATHER_READ` other than `pread` now means v1.2.2's reader (the mapping only with `TF_FLASHNEXT_PLE_IO=mmap`).
  - `0014`: `TF_FLASHNEXT_HC2_DN` and `TF_FLASHNEXT_HC2_UP` are gone. `TF_FLASHNEXT_HEAD_PIECE` is capped at a quarter of the chunk (768 rows at the 3,072-row chunk;
    half on v1.1.4): v1.2.2 sizes the prompt scratch by use, and the head's hidden branch runs four hyper-connection streams' rows through it. `config.sh` still sets 1536.
  - `0016`: the shared expert's side stream is v1.2.2's own (#1763, `TF_FLASHNEXT_SHARED_SIDE` on by default upstream; our value `2`, `_PRIO` and `_POISON` are gone).
    The lane-batched DeltaNet layers (`TF_FLASHNEXT_GDN_LANES`) are ported onto v1.2.2's log layout, up to 16 lanes a launch.
  - `0017`: the running-product stop rule; `TF_FLASHNEXT_COPY_LOG` is gone.
  - `0018` to `0020`: identities. An identity id equal to the served name or an alias is now refused at start (v1.1.4 served it abliterated), and so is a `first_layer`
    past the last layer. A pass whose rows ask for no identity launches nothing.
- New `0021`: under `--kv-cache fp8` the MTP head's own cache stays bf16 (`TF_FLASHNEXT_HEAD_KV=bf16`, the default; `fp8` keeps it fp8, other values are refused at load).
  It is one format for every stream, where v1.1.4 picked fp8 for streams within a twentieth of the full window. 992 bytes a position more: 18,880 bytes a token, 5.07 GiB a
  262,144-token stream instead of 4.83.
- Memory at start, same Spark, vision on, `PARALLEL=5`, a 4 GiB reserve: "model 74.70 GiB; 5 streams at once, 5.07 GiB each at a 262144-token window (fp8 caches), of 26.8 GiB
  left after a 4.0 GiB reserve; prompts in passes of up to 3072 rows, a 1.5 GiB prompt cache" (26.0 and 0.6 GiB on a test start, 27.7 and 2.3 GiB on the production start). The v1.1.4 build: model 75.92 GiB,
  4.78 GiB each, 27.6 to 29.1 GiB left, a 3.7 to 5.2 GiB prompt cache. With `TF_FLASHNEXT_HEAD_KV=fp8`: 4.83 GiB each, 26.7 GiB left, a 2.6 GiB prompt cache. The weights
  loaded in 45 s (the v1.1.4 build: 179 s on the restart after the same window).

Measured on the same DGX Spark (GB10) in the production shape (5 x 262,144, fp8 KV, vision on, MTP drafts, three identities loaded), `tools/bench_streams.py`: greedy,
256 tokens a request, median of 3. Before is v1.1.4 with patches `0001` to `0020`, after is v1.2.2 with this series. Gain is (after / before - 1); for TTFT a negative
number is better.

Decode, prose (total tok/s / per request tok/s / TTFT ms):

| Concurrent requests | Before | After | Total | Per request | TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 55.7 / 55.7 / 87 | 53.4 / 53.4 / 68 | **-4.1%** | -4.1% | -21.8% |
| 2 | 105.9 / 53.0 / 154 | 102.9 / 51.5 / 103 | **-2.8%** | -2.8% | -33.1% |
| 3 | 128.6 / 42.9 / 229 | 144.3 / 48.1 / 135 | **+12.2%** | +12.1% | -41.0% |
| 4 | 147.9 / 37.0 / 309 | 182.0 / 45.5 / 170 | **+23.1%** | +23.0% | -45.0% |
| 5 | 165.2 / 33.0 / 386 | 226.5 / 45.3 / 215 | **+37.1%** | +37.3% | -44.3% |

Decode, code:

| Concurrent requests | Before | After | Total | Per request | TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 47.5 / 47.5 / 85 | 45.2 / 45.2 / 68 | **-4.8%** | -4.8% | -20.0% |
| 2 | 77.7 / 38.9 / 154 | 92.2 / 46.1 / 102 | **+18.7%** | +18.5% | -33.8% |
| 3 | 101.0 / 33.7 / 220 | 124.3 / 41.4 / 135 | **+23.1%** | +22.8% | -38.6% |
| 4 | 120.7 / 30.2 / 300 | 167.5 / 41.9 / 170 | **+38.8%** | +38.7% | -43.3% |
| 5 | 137.4 / 27.5 / 380 | 197.6 / 39.5 / 202 | **+43.8%** | +43.6% | -46.8% |

Prefill, cold prompts (tok/s / TTFT s; the prompt lengths differ by a few tokens between the runs):

| Prompt | Before | After | Prefill | TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 4k | 2,396 / 1.66 | 2,367 / 1.68 | **-1.2%** | +1.2% |
| 8k | 2,540 / 3.13 | 2,553 / 3.10 | **+0.5%** | -1.0% |
| 16k | 2,557 / 6.17 | 2,599 / 6.08 | **+1.6%** | -1.5% |
| 32k | 2,567 / 12.28 | 2,520 / 12.53 | **-1.8%** | +2.0% |
| 64k | 2,515 / 25.06 | 2,470 / 25.53 | **-1.8%** | +1.9% |
| 128k | 2,395 / 52.58 | 2,398 / 52.50 | **+0.1%** | -0.2% |

Mean of the rows: prose total +13.1%, code total +23.9%, prefill -0.4%. Not a gain: one request (-4.1% prose, -4.8% code), two requests' prose (-2.8%), and
the 4k, 32k and 64k prefill points (-1.2% to -1.8%). A single request measured sparkDash-style (400 tokens, three runs, median; prose at temperature 0.7 with thinking on,
code at temperature 0 with thinking off): code 90.5 -> 93.7 tok/s (+3.5%), prose 51.6 -> 47.5 (-7.9%; single prose readings spread 47.5 to 60.3 before and 45.9 to 59.4 after).
sparkDash itself was not run.
- With `TF_FLASHNEXT_HEAD_KV=fp8` (the head cache in fp8 too), against the default: 5 streams prose 206.8 tok/s (-8.7%), code 180.8 (-8.5%); 1 stream prose 49.3 (-7.7%),
  code 44.7 (-1.1%); single code request 77.3 tok/s (-17.5%), prose 49.9 (+5.1%, within its spread).
- On the way, same harness: v1.2.2 with `0001` to `0003` only decoded prose at 38.2 / 141.6 tok/s at 1 / 5 streams, code at 36.1 / 134.5, and prefilled at 1,875 to 1,997 tok/s;
  with `0001` to `0009`, prose 46.8 / 170.8, code 37.8 / 139.2, prefill 2,130 to 2,280. The later patches carry the speed.
- Checks on the after build, all passing: `tools/exact.py` (six drafted greedy replies, 545 drafts accepted, equal the `"draft": false` ones; six concurrent equal the
  one-at-a-time ones), `toolcheck.py` 3/3, `visioncheck.py`, `prompt_reuse.py 30000 3` (worst 99.3%), `verify_ablate.py` with the stock id and the three identities (same
  greedy replies cold and resumed, each id from its own state), and `tf-cuda-test` `flashnext-kv8`, `hc-fuse`, `flashnext-gdn-lanes`, `flashnext-cand`, `nvfp4-fact`,
  `flashnext-attn`, `flashnext-hc`, `flashnext-draft-affine`, `flashnext-shared`, `flashnext-fp8-experts`, `lane-half` and `flashnext-pages`. Not run yet on v1.2.2:
  the sampled-exactness check, the 200k needle, forced and structured outputs on live requests, `tools/context_boundary.py`, and `ABLIT=1`.
- README: v1.2.2 throughout; the performance tables are the `bench_streams.py` before and after above (the v1.1.4 sparkDash tables stay in the entry below); KV and memory
  numbers of this build; the patch table and knob table for the new series. Removed: the 1,048,576-token window (`start.sh` refuses past 262,144, as it did on v1.1.4) and
  the n-gram table read "through the page cache" (patch `0013` reads it past the page cache).

**2026-10-30: `ABLIT` (new, off by default).** `ABLIT=1` serves NVIDIA's FP4 checkpoint with drowzeys's Keys house-qsa abliteration overlay
(`drowzeys/keys-Qwen3.8-Flash-Next-NVFP4-FP4-QAD-house-qsa-L3-47` @ `c44f5b92`): `self_attn.o_proj` of the 12 attention (QSA) layers (L3 to L47), from a
~190 MB sidecar. `scripts/prepare.sh` downloads the sidecar (the overlay is gated: `HF_TOKEN`) and `scripts/ablit_view.py` builds a folder of symlinks to the stock snapshot plus the
sidecar, with an index that maps the 24 names to it; the stock checkpoint is not modified. Folder builder checked against the real sidecar and the stock index and shard header
(`tools/test_ablit_view.py` offline); a server booted from the overlaid folder on a Spark and answered `/health` (v1.1.4, CUDA); no exactness, needle or refusal run on it yet. `ABLIT=0` changes nothing: the prepared-state marker only gains a field when `ABLIT=1`.

**Measured gains of the v1.1.4 build (patches 0001 to 0017) over the db281878 build (patches 0001 to 0015), sparkDash on the same Spark, 2026-10-27.**
The "before" numbers are the sparkDash tables the README carried (db281878 + patches, patch 0014 era); the "after" numbers are a new sparkDash run on the
v1.1.4 build. Prose was run at temperature 0.7 with thinking on, code at temperature 0 with thinking off; the README did not record the earlier run's
sampling settings, so the prose and code comparisons are indicative rather than a controlled A/B. Three concurrent requests were not run, so that row has no
comparison. Gain is (after / before - 1); for TTFT a negative number is better. One run each: single readings vary by about 3%, and single-stream prose by up to 15%.

Decode, prose (aggregate tok/s / per request tok/s / TTFT ms):

| Concurrent requests | Before | After | Aggregate | Per request | TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 46-55 (50.5 midpoint) / 195 ms | 55.6 / 136 ms | **+10.1%** (+1.1% to +20.9% over the 46-55 spread) | +10.1% | -30.3% |
| 2 | 73.5 / 38.1 / 204 | 95.4 / 49.4 / 234 | **+29.8%** | +29.7% | +14.7% |
| 4 | 106.4 / 27.9 / 243 | 145.1 / 38.1 / 300 | **+36.4%** | +36.6% | +23.5% |
| 5 | 132.7 / 27.7 / 266 | 156.1 / 35.0 / 370 | **+17.6%** | +26.4% | +39.1% |

Decode, code:

| Concurrent requests | Before | After | Aggregate | Per request | TTFT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 67.9 / 67.9 / 181 | 110.5 / 110.5 / 164 | **+62.7%** | +62.7% | -9.4% |
| 2 | 100.1 / 51.3 / 330 | 147.2 / 78.7 / 212 | **+47.1%** | +53.4% | -35.8% |
| 4 | 131.2 / 34.8 / 323 | 192.9 / 52.7 / 374 | **+47.0%** | +51.4% | +15.8% |
| 5 | 149.7 / 31.9 / 324 | 217.6 / 48.0 / 403 | **+45.4%** | +50.5% | +24.4% |

Prefill, cold prompts (tok/s / TTFT s; the prompt lengths differ by a few tokens between the runs):

| Prompt | Before | After | Prefill | TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 4k | 2,665 / 1.73 | 3,050 / 1.52 | **+14.5%** | -12.1% |
| 8k | 2,583 / 3.36 | 2,956 / 2.95 | **+14.4%** | -12.2% |
| 16k | 2,501 / 6.74 | 2,839 / 5.95 | **+13.5%** | -11.7% |
| 32k | 2,430 / 13.67 | 2,735 / 12.16 | **+12.6%** | -11.0% |
| 64k | 2,331 / 28.30 | 2,230 / 29.57 | **-4.3%** | +4.5% |
| 128k | 2,197 / 59.86 | 2,269 / 57.94 | **+3.3%** | -3.2% |

Mean of the rows: prose aggregate +23.5% (1, 2, 4, 5 requests), code aggregate +50.5%, prefill +9.0% (+13.8% from 4k to 32k).
Not a gain: time to first token under load. At four and five concurrent requests it is 16% to 39% higher than before (prose and code), and the 64k prefill point is
4.3% lower than the earlier run. The 64k reading is also below this run's own 32k and 128k points, so it looks like noise, but it has not been repeated.
Against the earlier Python-engine build (prose 54.4, 81.3, 101.6, 123.1 tok/s at 1, 2, 4, 5 requests; code 84.9, 128.3, 159.5, 181.9; prefill 2,315 tok/s at 4k, 1,889 at 128k) the new
numbers are prose +2%, +17%, +43%, +27%; code +30%, +15%, +21%, +20%; prefill +32% at 4k and +20% at 128k.

**TensorFold v1.1.4 (the latest release) with our changes re-implemented on its own Flash Next CUDA engine.**

v1.1.4 replaces the engine the earlier patches were written against, so patches 0001 to 0031 of the db281878 series are retired and the
recipe now carries seventeen patches on v1.1.4 (`patches/0001` to `0017`):
- `0001`, `0002`: v1.1.4 loads NVIDIA's quantized vision tower (MXFP8 attention, NVFP4 MLP and merger decoded to bf16 at load); the image-token budget goes to 16384.
- `0003`: `--kv-cache fp8` for Flash Next (5 full 262,144-token windows fit; stock v1.1.4 fits 3). `0005`: the fp8 attention reader keeps the next tile in registers, the MTP head's cache stays bf16 and its rows are 4-bit.
- `0004`, `0006`: the prompt expert tile and prefill work (no drain between prompt chunks, no zero fill of the fp32 `y` buffer, vectorised hyper-connection kernels, a 128x128 MXFP8 prompt tile for prompt passes only, 3072-row chunks).
- `0007` to `0011`: sampled requests (temperature above 0) join the batched draft pass, GPU top-k candidates with a 3x faster kernel, a round-cost model (off), the n-gram rows of all lanes gathered in one pass, and host draws on worker threads. Settings in `scripts/config.sh`, all bit-identical in output: `TF_FLASHNEXT_SAMPLED_HEADS`, `SAMPLE_CAND`, `GATHER_EARLY`, `HOST_DRAW_THREADS`.
- `0012`, `0013` (round 2, from profiling the previous build's rounds side by side with this one): a partly rejected draft window no longer replays the DeltaNet state (the kept rows wait in a log and the next verify pass applies them, `TF_FLASHNEXT_KEEP_LATE`, about 3 ms a 5-stream round); the n-gram table is read with `pread` by a thread pool with read-ahead (the draft tokens' rows during the head step, the next prompt chunk's rows during the current one) instead of an mmap that page-faults (`TF_FLASHNEXT_GATHER_READ=pread`, `DRAFT_AHEAD`, `WARM_AHEAD`; the join wait at 5 streams fell from 4-8 ms to about 1 ms, major faults from 44,600 to 2,900 over a 5-stream run), and the last two prompt chunks are evened out when the last would be under 512 rows (`TF_FLASHNEXT_PREFILL_TAIL`). Same bits (exact, sampled-exact compare, toolcheck, visioncheck, prompt_reuse, 200k needle).
  5 streams, 300 tokens, 3 reps, same prompts, tok/s, previous build / this build / the db281878 build: greedy prose 100.6 / 106.4 / 110.7, greedy code 126.0 / 137.6 / 149.3, sampled prose 91.7 / 101.3 / 100.8, sampled code 108.6 / 121.7 / 122.0, 1 stream sampled 38.6 / 41.4 / 37.3; prefill 3k / 13k / 26k tokens 1,713 / 1,964 / - vs 1,844 / 2,021 / 2,042 vs 2,223 / 2,312 / 2,341.
- `0014`, `0015` (round 3, prefill): the hyper-connection normalize, down GEMM, up GEMM and mix run as fused kernels in prompt passes (`TF_FLASHNEXT_PROMPT_HC2`), the shared expert's rows go straight into the y slot (`PROMPT_SHARED_DIRECT`), the routed experts use the shared-memory row tiles from 256 rows and the MTP head takes prompt pieces of 1536 rows (`PROMPT_EXPERT_TILE_ROWS`, `HEAD_PIECE`); the MX128 MXFP8 prompt tile runs with two pipeline stages and two blocks an SM (`PROMPT_GEMM2`, 15-25% faster per call). All bit-identical to the unfused path (tf-cuda-test hc-fuse, exact.py, pDS-sampled-exact). The memory reserve default is now 9 GiB: the fused path's scratch takes ~0.55 GiB of the pool and five full 262,144-token windows need 23.9 GiB; keep nothing large running on the Spark while the server starts.
  Live build, same harness, tok/s, db281878 build / v1.1.4 round 2 / now: cold prefill 3k 2,223 / 1,844 / 2,033, 13k 2,312 / 2,021 / 2,369, 26k 2,341 / 2,042 / 2,411, 52k 2,310 / 2,024 / 2,381; 200k needle prefill 107.6 s / 115.9 s / ~100 s; 5 streams greedy prose 110.7 / 106.4 / 104.6, greedy code 149.3 / 137.6 / 130.2, sampled prose 100.8 / 101.3 / 99.1, sampled code 122.0 / 121.7 / 118.8; 1 stream sampled prose 37.3 / 41.4 / 43.0. Single runs, +-4% noise. Remaining gap: greedy code decode (-13%: the old engine's copy-window drafts), greedy prose -6%, 3k prefill -9%.
- `0016` (round 4, decode): the shared expert runs on a second stream beside the routed experts in decode rounds, windows and head passes (`TF_FLASHNEXT_SHARED_SIDE`), and a shared round takes every lane's DeltaNet rows in three launches a layer instead of five a lane (`TF_FLASHNEXT_GDN_LANES`, needs `KEEP_LATE`; 432 fewer kernels and 360 fewer copies a 5-stream round). Both on by default, bit-identical (exact.py, pDS-sampled-exact, `tf-cuda-test flashnext-keep-late` byte-exact).
  Same harness, 5 streams, 300 tokens, 3 reps, tok/s, round 3 / now / the db281878 build: greedy prose 104.6 / 108.8 / 110.7, greedy code 130.2 / 139.1 / 149.3, sampled prose 99.1 / 103.7 / 100.8, sampled code 118.8 / 128.4 / 122.0; 1 stream sampled 43.0 / 40.8 / 37.3 (within noise of round 3); prefill unchanged (3k 2,042, 13k 2,381, 26k 2,410, 52k 2,378); 200k needle prefill 100.7 s. Checks: exact.py --pad 3000, pDS-sampled-exact, toolcheck 3/3, visioncheck, prompt_reuse 30000 (worst 99.3%), needle 200k.
- `0017` (round 4, decode): the draft chain's stop rule of the db281878 build comes back (v1.1.4 parses a negative `TF_FLASHNEXT_CONFIDENCE` but treats it as "never stop"): keep draft j while the running product p1*...*pj of the draft probabilities is at least 0.4, up to `TF_FLASHNEXT_PRODUCT_STREAMS`=5 streams drafting together (the per-draft floor 0.5 above). It only changes how many draft rows a window asks for, so replies are unchanged. Measured on the previous build, same harness: greedy code +4.3% at 5 streams, +10.2% at 3, +13.6% at 1; prose and sampled within noise. Copy-window proposals were measured and are not the difference (2% of windows). `TF_FLASHNEXT_CONFIDENCE=0.6` restores the stock rule; `TF_FLASHNEXT_COPY_LOG=1` prints copy-window statistics.
- `libtfgrammar.so`: structured output (`response_format`, `guided_*`) and `tool_choice: "required"` or a named function (also Anthropic's `{"type":"any"}`) returned HTTP 400 on the first v1.1.4 build, because
  the grammar library is not part of the source build. The image now copies it out of TensorFold's own v1.1.4 release archive (aarch64, SHA-256 pinned in `config.sh`, with xgrammar's and dlpack's Apache-2.0
  notices in `/opt/tensorfold/share/doc/tensorfold/LICENSES-grammar` and in `NOTICE`). Checked live: a forced call returns `get_weather {"city":"Paris"}`, a JSON schema returns a valid object, and the gates
  (exact, toolcheck 3/3, visioncheck, prompt_reuse 99.3%) and speeds are unchanged (5 streams: greedy prose 112.9, greedy code 137.8, sampled prose 102.1, sampled code 127.2; prefill 2,035 / 2,384 / 2,417 / 2,383 tok/s at 3k / 13k / 26k / 52k).
  This answers the structured-output ask of #66 and #69 without their patches.
- Known limits of the v1.1.4 build (2026-10-27): `CHECKPOINT=int4` is not supported on this branch. `PARALLEL` above 5 does not fit at 262,144 tokens with the default 9 GiB reserve
  (`PARALLEL=8` needs 38.27 GiB, the budget leaves about 27 to 29 GiB; `PARALLEL=6` starts with a 7 GiB reserve but leaves 0.2 GiB of prompt cache and `prompt_reuse.py` fails).
  `tools/context_boundary.py` now accepts the streamed over-limit refusal as an error inside the stream (v1.1.4 no longer answers HTTP 400 before the stream opens).
  The README was rewritten for v1.1.4: current sparkDash tables, the new settings, the 17 patches, KV and memory numbers of this build; the old `bench_streams.py` tables, the INT4 tables
  and the 1.0.0 system-memory-cache notes were removed.
- Image: libjpeg-turbo 3.1.4.1 and libwebp 1.6.0's decoder are built from checksummed sources (JPEG and WebP input); `fatbins native` only, since v1.1.4's `install` step does not compile (`contract_controls.cu`, `w4a8_tests.zig`; fixed inside patch 0004).
- Already in v1.1.4 and dropped from our series: image-prompt reuse (#5), random seeds without a `seed` (`--prompt-seed` restores prompt-keyed seeds), supersede-style cache eviction, the free-after-drain fix for #67. Checkpoint `CHECKPOINT=int4` is not supported by this engine.
- Measured on one Spark against the previous build (db281878 + the old patches), 5 streams, 300 tokens, same prompts: greedy prose 100.6 vs 110.7 tok/s (distinct prompts), sampled prose 91.7 vs 100.8, 1 stream sampled 38.6 vs 37.3 (faster); prefill 1,713 / 1,964 tok/s at 3k / 13k tokens vs 2,223 / 2,312. v1.1.4 is 10 to 15% behind the previous build at 5 streams and 10 to 15% behind on prefill, and ahead at 1 stream. `tools/exact.py`, `toolcheck.py`, `visioncheck.py`, `prompt_reuse.py` and a 200k needle all pass. The earlier "193 tok/s at 5 streams" came from 5 identical prompts.

**Published image and `scripts/publish-image.sh` (2026-10-30).**

- The image of this patch set (patches `0001` to `0017`, with the `0013` fix; `tf.patches=4baf16137ecd`) is published as
  `ghcr.io/miaai-lab/qwen3.8-flash-next-single-dgx-spark-tensorfold:v1.1.4-eab8582-4baf16137ecd` and `:latest` (digest `sha256:5c6c42b9747318c1cd8b6cb85cb69493fff2e82cb23b61e49b9cf54cd09ac28e`). It was built from `main` at
  `fd6fa8b` by `scripts/prepare.sh` and checked to run (`tensorfold-native 1.1.4`); it has not been started on a GPU with a model. `:latest` used to be the
  1.0.0 image (`zig-db28187-4144696f21e3`, INT4); that tag stays in the registry. `scripts/config.sh` now names the tag and digest, so `prepare.sh` pulls this image by digest instead of building it; `PULL=0` still builds locally.
- `scripts/publish-image.sh` works again: it required the label `tf.kernels=present`, but `prepare.sh` sets `embedded`, so it refused every image. Its description label said
  INT4-AutoRound; it now says NVIDIA FP4 QAD.

**Triage fixes (2026-10-30): a failed n-gram read, `stop.sh`, and the prefill benchmark's cache guard.**

- Patch `0013`: when a `pread` of the n-gram table failed, `Ngram.fill` returned from the whole gather, so the rows after the failed one kept whatever the output
  buffer held and the reply was computed from the wrong n-gram embeddings, with no error. It now takes that one row from the mapping and goes on. Only the error path
  changes; a read that succeeds takes the same code as before. Reported by [slogonomo](https://github.com/slogonomo) (#83). Test, in the patch (`cuda_ple_reader_test.zig`): it
  fails every read of one shard and compares the gathered rows with the mapped ones; before the fix the rows after the first failure came back unwritten. The image hash changes (the patch text did), so
  `scripts/prepare.sh` built the image locally until the prebuilt one below was published.
- `stop.sh` no longer evaluates what `/health` answers. It compared the `running` value in `(( ... ))`, where bash runs a command inside an array subscript (`HOME[$(cmd)]`) as the user
  who ran `stop.sh`, and a value that was not a number (a boolean, a name) stopped `stop.sh` before it stopped the container. The count is now read as a non-negative integer in Python and checked
  again in bash; anything else counts as 0. Reported by [slogonomo](https://github.com/slogonomo) (#82). Test: `tools/test_stop_health.py`.
- `tools/bench_streams.py` and `tools/bench.py` no longer stop on v1.1.4: every prompt starts with the same 44 tokens of the chat template, which the engine resumes from, so `cached == 0` never held. A prompt
  counts as fresh while it reuses at most 256 tokens; a real prompt-cache hit still stops the run. The prefill rate is the tokens actually prefilled (prompt minus cached) over the
  server's prefill seconds, and `bench_streams.py` prints `cached` on each row. Reported by [zankie](https://github.com/zankie) (#86). Test: `tools/test_bench_stats.py` runs `bench_streams.py` against a fake server.
- README: how sparkDash takes its decode figures (formula and prompts; the code prompt forbids comments and docstrings, so other prompts decode at another speed) for #85, and that
  `--prompt-cache-gib` is a cap, not a reservation, with `--prompt-cache-over-cap` refused on CUDA, for #81.
- Reviewed and not merged: PR #84 (patch `0018`, TensorFold's `3abeeff` backported by [devopsfortunato](https://github.com/devopsfortunato): applies on `0001` to `0017`, unit tests pass, waits for a byte-identical check on a GPU) and
  PR #20 (Dutch draft vocabulary by [Timminater](https://github.com/Timminater): adds CI and a dependency file and lab data; its 48-line loader patch could come alone). Still open and unfixed: #40 (v1.1.4 puts a call to an
  undeclared tool back into `content`; upstream's fix no longer applies, so it needs a recipe patch to `tool_parse.zig` and `tool_stream.zig`), #81 (the resume cost at 220k tokens needs a GPU profile) and #68, #76, #77, #21, #25, #16 as feature requests.

**Triage of the open pull requests and issues (2026-10-25): two ports, one new setting and README notes.**

- `patches/0021-flash-next-sliced-fill-one-at-a-time.patch`, from [BadAd84](https://github.com/BadAd84)'s PR #53 and hand-rebased onto the FP4 engine tree: with
  `TF_FLASHNEXT_FILL=1` (without `FILL_FAIR`), prompts that arrive together are filled one after another; before, a second fill returned
  `PromptBuffersBusy` and every filling prompt ended with that error, and a resume's MTP absorb could overwrite another prompt's open chunk. The resume's
  absorb now runs when its own chunk opens. It does not fix #71 (one filling prompt, `CudaFailed`), which has a different trigger.
- `patches/0031-server-random-seed.patch`, new, for #75 and #68: `TENSORFOLD_RANDOM_SEED=1` makes a sampled request without a `seed` draw a fresh one, as
  OpenAI's API does. Off by default (the engine keys an omitted seed to the prompt, which keeps the `exact.py` and `"draft": false` comparisons
  reproducible); an explicit `seed` always wins. Two server tests; they fail without the change.
- Patch 0030 (below) was merged with review fixes: its image key moved to `server/media_match.zig` with length-prefixed fields, a wider identity
  (up to 248 bits) and no key for runs under 4 rows, with four tests, and `zig build test` now also runs the core `engine_api` tests (lane host, prompt
  cache), which were not built before. Both 0029 and 0030 were credited to [tempeste](https://github.com/tempeste).
- README: the NV_ERR_NO_MEMORY section corrected and extended by [hecisaza](https://github.com/hecisaza) (PR #64); a "Thinking and sampling" list on
  `thinking_budget`, the prompt-keyed default seed, the ignored penalty fields, control tokens in the reasoning and `tool_choice: "required"` without
  thinking (#7, #68, #74, #75, #76).
- Not merged: structured output (#69, #66; a new xgrammar build dependency and compile limits, left for a decision) and the stacked engine patches
  0010 to 0028 of BadAd84 (#35 to #63, written against the INT4 build: they need a rebase onto patches 0011 to 0015, a new number and a re-measure on the
  NVIDIA FP4 checkpoint). `zig build test` on the pinned TensorFold `db281878` with patches 0001 to 0031 applied in order: 235 of 235 tests (clean cache; no GPU, so the kernels and
  the byte-identical claims of 0021, 0029 and 0030 rest on their authors' and reviewers' runs).

**Image prompts resume the prompt cache: the next turn after a screenshot prefills only its new rows (#5).**

- `patches/0030-flash-next-image-prompt-reuse.patch`: a prompt with an image was neither kept nor resumed, so every turn of a conversation with an
  image prefilled from its first token, the long system prompt included. Image placeholder rows were all the same token, so a token match could not
  tell two images apart. Each image's rows now carry match ids from a SHA-256 over its data URL bytes, its detail and its rotary grid (an https
  image's hash also takes its feature rows, as the URL's content may change), so the cache resumes up to the first row where two prompts differ, image
  or text. On resume the rotary table and the features of the kept rows are attached before the prompt continues; each prompt segment gets only the
  images before its cut. Videos are not kept.
  - A segment whose images are refused for memory at a kept mark ends that request alone; its fill is freed once.
  - A deferred fair-fill begin (`TF_FLASHNEXT_FILL_FAIR=1`) resumes only the kept state it saw (its generation); a state evicted meanwhile means a
    prefill from 0. Works with `TF_FLASHNEXT_FILL_FAIR` off and on.
  - `TF_FLASHNEXT_MEDIA_REUSE=0` restores the old rule. One rank only.
- Before and after, same server settings (defaults, NVIDIA FP4 checkpoint, 5 x 262,144 fp8), a 12.2k-token system prompt, temperature 0:

  | request | prompt | 0015: cached, prefill | 0030: cached, prefill |
  |---|---:|---:|---:|
  | text only, cold | 12,226 | 0, 6.56 s | 0, 6.58 s |
  | image A, first turn | 12,528 | 0, 6.24 s | 11,687, 0.93 s |
  | image A, next turn | 12,614 | 0, 6.29 s | 12,521, 0.35 s |
  | image B in place of A | 12,614 | 0, 6.28 s | 12,199, 0.72 s |
  | text only, next turn | 12,260 | 12,219, 0.25 s | 12,219, 0.28 s |
  | image A turn repeated | 12,614 | 0, 6.30 s | 12,607, 0.19 s |

  Every reply has the same token hash on both builds (image B is read as its own text, not image A's). With `TF_FLASHNEXT_FILL_FAIR=1` the hashes and
  cached counts are the same; with `TF_FLASHNEXT_MEDIA_REUSE=0` every image request is cached 0, as on 0015.
- Checks: `tools/exact.py` passes with the same token hashes as 0015, `tools/toolcheck.py` 3/3, `tools/visioncheck.py` (also with fair fill and with
  reuse off), `tools/prompt_reuse.py 30000` (worst follow-up resumed 99.3%). `zig build test`: 203 of 203 (202 on 0015). Prefill and decode are
  unchanged: 100k prompt 1,969 tok/s (1,974 on 0015), decode code 49.3 tok/s, chat 42.1 (the same).

**Free after drain and admission reclaim: no more `CUDA_ERROR_ILLEGAL_ADDRESS` after a refused prompt, and kept prompt states give way to new requests.**

- `patches/0029-flash-next-free-after-drain-admission-reclaim.patch`, three parts:
  - Free after drain (always on): `Region.deinit` unmapped a sequence's memory without waiting for the GPU, so a sequence
    freed while its prompt kernels were still queued (a prompt refused for room mid-fill, a kept state evicted during its fill
    copy) could kill the CUDA context with `CUDA_ERROR_ILLEGAL_ADDRESS`. Freeing a sequence or a kept state now drains the context
    first (`Engine.drain`, `freeSeqDrained`). The toy engine models queued work, and two new unit tests fail without the drains.
  - Admission reclaim (`TF_FLASHNEXT_ADMIT_RECLAIM`, on): kept prompt states share the sequence pool with live requests, and a
    prompt that did not fit was refused with `NoRoom` even when idle kept states held the room. Admission now frees kept states
    (superseded first, then least recently used, never the state the prompt resumes or one a lane holds), and only when that
    makes the prompt fit. `0` refuses as before.
  - Supersede (`TF_FLASHNEXT_SUPERSEDE`, on): a conversation's next turn frees the kept state it resumed once it keeps a longer
    one, so the cache holds about one state a conversation instead of one a turn. `0` turns it off.
  - The startup log says `prompt cache: supersede on|off, admission reclaim on|off`. One rank only.
  - Kept states are told apart by an entry id and fill copies by a generation, so a deferred fair fill (`TF_FLASHNEXT_FILL_FAIR=1`)
    never begins from a state that was freed and reused.
- NoRoom repro: three long conversations (30k, 100k and 100k tokens, two turns each) fill the prompt cache, then 5 concurrent ~2,000-token
  prompts with `max_tokens` up to the window. `./start.sh --prompt-cache-gib 12`, otherwise defaults: 0015 admitted 3 of 5 and refused 2 with
  HTTP 500 `NoRoom`, in each of two runs (8 states, 11,854 MiB kept). 0029 admitted 5 of 5 in both runs, freeing 1 and then 4 kept states, with 0 `NoRoom`
  and 0 CUDA errors. At the default cache budget (a quarter of the pool) five full windows plus the cache still fit, so neither build refused.
- Checks (defaults, NVIDIA FP4 checkpoint, 5 x 262,144 fp8): `tools/exact.py` passes with the same token hashes as 0015 (6 drafted replies, 495 drafts
  accepted, equal to `"draft": false`; concurrent equal to serial), before and after the other checks. `tools/toolcheck.py` 3/3, `tools/visioncheck.py`,
  and `tools/prompt_reuse.py 100000 4 --other` pass (worst follow-up resumed 99.8%). `zig build test`: 206 of 206 (202 on 0015).
  Prefill and decode are unchanged: 100k prompt 1,973 tok/s (1,974 on 0015), 50k 2,062 (2,057), decode code 49.2 tok/s (49.3), chat 42.1 (42.1).
- On a DGX Spark serving several long-context coding agents, 19 hours with an earlier form of the same change: 0 `NoRoom`, 0 CUDA errors, 66 kept
  states freed by admission and 6,166 superseded.
- Open pull requests already claim patch numbers 0016 to 0028, so this one is 0029.

**Faster prompt prefill on the NVIDIA FP4 checkpoint (+13 to 15%), and an opt-in fair prefill for mixed loads.**

- `patches/0014-engine-prompt-expert-tile.patch`: the routed experts of prompt chunks of 1,024 rows or more run through a new shared-memory kernel
  (`fn_experts_tile.cu`: 64 token-expert pairs a CTA, activations staged once in shared memory, weights by `cp.async`; same arithmetic and rounding as the
  older kernels, so the output bits are identical). On by default: `TF_FLASHNEXT_PROMPT_EXPERT_TILE=2` (gate/up and down; `1` gate/up only; `0` the older
  kernels); `scripts/config.sh` exports it. Two ranks keep the older kernels unless it is set. Decode and chunks under 1,024 rows are untouched.
  Paired alternating runs, tile off and on, 3 server starts each, median of 3 prompts: 4k 2,090 to 2,397 tok/s (+14.7%), 16k 2,174 to 2,474 (+13.8%),
  32k 2,161 to 2,450 (+13.4%). sparkDash: 4k 2,325 to 2,665 tok/s, 16k 2,191 to 2,501, 128k 1,947 to 2,197. Five 100k-token prompts in 250 s (265 s).
- `patches/0015-engine-fair-prefill.patch`, off by default (`TF_FLASHNEXT_FILL_FAIR=1`; `TF_FLASHNEXT_FILL_LAYERS`, `TF_FLASHNEXT_FILL_AGING`): prompts are
  filled in two-layer slices, one owner of the prompt buffers handed on at chunk boundaries, shortest prompt first with aging. Five 100k prompts, a running
  decoder and a short request every 20 s: shorts wait 1.8 s median and 3.9 s worst (187 s and 256 s before), the decoder's longest gap 0.27 s (12 to 15 s per
  long prompt, up to 218 s). Costs about 20% of the total time of such a mixed load; idle prefill is unchanged. One rank only. The unit tests compile again
  (the round-log commit had broken `zig build test`).
- Checks on the default build (tile on): the 7-prompt greedy test has the same token hashes as before (and as with the tile off), drafted equal to
  `"draft": false` and concurrent equal to serial (`tools/exact.py`), teacher-forced 2,270 of 2,295 (98.91%), `tools/toolcheck.py` 3/3, `tools/visioncheck.py`,
  a 194,723-token needle (prefill 99.4 s), five 100k prompts plus six shorts without a crash or hang, all answers right. With `TF_FLASHNEXT_FILL_FAIR=1`:
  the same 7-prompt hashes, exact.py, toolcheck, visioncheck and needle pass, no `PromptBuffersBusy`.
- README Performance tables re-measured with sparkDash on the final build; decode is unchanged (prose 1 stream 48.5 tok/s, 5 streams 132.7; code 67.9 and 149.7).

**The default checkpoint is now NVIDIA's QAD FP4 export; INT4-AutoRound is optional.**

- `./start.sh` serves `nvidia/Qwen3.8-Flash-Next-FP4-Local` (NVIDIA's quantization-aware-distilled FP4 checkpoint, close to bf16: 91.5% GPQA Diamond and
  88.7% ToolEvalBench against 92.2% and 89.4% for bf16, per its model card). `CHECKPOINT=int4` (or `CHECKPOINT=int4` in `.env`) serves azampatti's
  INT4-AutoRound as before. New README section "Choosing the checkpoint (FP4 or INT4)" explains the switch, the downloads, the memory each needs and how to
  check which one is running. `scripts/config.sh` has a per-checkpoint pin, download size, `WEIGHTS_GIB` (81 GiB measured for the NVIDIA one, 66 for INT4)
  and label; `prepare.sh` verifies either format; `start.sh`'s memory check and banner follow the checkpoint (about 108 GiB `MemAvailable` needed for FP4,
  93 for INT4). `PARALLEL` is 5 by default (was 8, for INT4): five full 262,144-token windows fit the 24.36 GiB pool the FP4 checkpoint leaves.
- `patches/0012-engine-nvidia-fp4.patch`: the Zig engine loads and runs the NVIDIA checkpoint: the config and `quantized_layers` it declares, the
  CSF-compressed NVFP4 routed-expert scales (new `cuda_csf.zig`), MXFP8 attention, DeltaNet, indexer and shared-expert linears (qmmf mode 2 for
  decode rows, the prompt GEMM for prompt rows, byte-equal to the Python implementation on real layers), fp32 hyper-connection and n-gram norms, NVFP4 MTP
  experts, and the 26.8 GiB NVFP4 n-gram table (new `cuda_ssd_table.zig`: a pread pool with dedupe, rows bit-equal to the Python table) with read-ahead of the
  next prompt chunk's rows (`TF_FLASHNEXT_WARM_AHEAD=0` off; +3.5% prefill). The safetensors index read limit is raised.
- `patches/0011-vision-nvidia-fp4.patch`: the vision helper reads this checkpoint's quantized tower (MXFP8 attention, NVFP4 MLP).
- `patches/0013-engine-tune.patch` (and `scripts/config.sh`): `TF_FLASHNEXT_DEPTH` 6 and `TF_FLASHNEXT_PRODUCT_STREAMS` 5 (the engine's 15 drafts a round cost
  20 to 28% at 3 to 5 streams); a prompt the server has served before keeps a state one token short of its end, so a repeat prefills one row
  (`TF_FLASHNEXT_REPEAT_CACHE=0` off); an idle server waits 3 ms for requests sent together (`TF_FLASHNEXT_ADMIT_WAIT_MS`), so a burst prefills in one pass and
  decodes in step instead of staggered; `TF_FLASHNEXT_ROUND_LOG=1` logs a round's time by part. Greedy output is unchanged by these.
- Checks on the NVIDIA checkpoint: the 7-prompt greedy test is identical across drafted, serial and repeated runs; teacher-forced against our Python build the Zig
  engine picks the same next token at 98.9% of 2,295 positions (the disagreements are near-ties); tool calls, image input and a 194,723-token needle pass; five
  100k-token prompts plus six short ones at once ran without a crash or hang (short requests wait for the long prefills, since prefill is serial).
- Measured on the Spark itself with [sparkDash](https://github.com/MiaAI-Lab/sparkDash): prose decode 46.2 / 72.8 / 88.1 / 106.5 / 132.1 tok/s and code decode
  66.7 / 101.9 / 117.8 / 133.7 / 150.1 tok/s at 1 to 5 requests; prefill 2,325 tok/s at 4k to 1,947 tok/s at 128k (TTFT 1.95 s to 67.5 s). The README's
  Performance section leads with these; the INT4 numbers follow below them, and `tools/bench_streams.py` (new: decode at 1 to 5 requests, prose and code, and
  prefill 4k to 128k, median of 3) gives a second set. The KV and memory section now states the FP4 pool: 24.36 GiB, about 1.46 million fp8 tokens.
- README, `CREDITS.md` and `NOTICE` describe the NVIDIA checkpoint (NVIDIA Open Model Agreement; the base model's Qwen Community License 1.0 applies too) and keep
  INT4-AutoRound as the optional checkpoint. Credits for the NVIDIA FP4 support in the Zig engine go to the TensorFold Contributors and MiaAI-Lab.
- `scripts/prepare.sh` takes `DOCKER_BUILD_ARGS` (empty by default; e.g. `--network host` on a machine where Docker builds cannot resolve DNS).


Script and tool fixes:

- `start.sh` reads `MemAvailable` from `/proc/meminfo`. It used `free -g | awk '/^Mem:/'`, which came back empty on
  non-English systems (`Speicher:`, `内存：`) and refused to start. Reported by
  [shuaixn](https://github.com/shuaixn) (#37) and [Siphi1239](https://github.com/Siphi1239) (#39). Test:
  `tools/test_start_meminfo.py`.
- `tools/bench.py` reads the 1.0.0 stream stats (`usage` arrives in its own chunk; `prefill_seconds`,
  `tokens_per_second`, `usage.prompt_tokens_details.cached_tokens`) and keeps the 0.6.x names as a fallback. Its
  prompt-cache guard defaulted to 0 and no longer passed for the right reason. Reported by
  [naeemakhtar110](https://github.com/naeemakhtar110) (#38). Test: `tools/test_bench_stats.py`.
- The ready summary of `start.sh` names the KV cache type in use (it always said `bf16 KV`). Authored by
  [mcclanahanaman](https://github.com/mcclanahanaman) (#51).

## [1.0.0] - 2026-10-08

TensorFold's Zig engine (`tensorfold-native`, TP=1). Engine `37763df`, merged into `zig-single` as `453439d`
(owner build `20e709a` plus the graph-failure fallback and the full-window admission fix). `patches/0001`–`0009`
are that tree against TensorFold `db281878`. `zig/src/cuda/graph.zig` ships in
`patches/0001-build-registry-server.patch`. The kernel set is unchanged (`KERNEL_SOURCE_MTIME=1791318675`; the
kernel-set check passed, 320 kernels).

Image `ghcr.io/miaai-lab/qwen3.8-flash-next-single-dgx-spark-tensorfold:zig-db28187-4144696f21e3` and `:latest`
(`sha256:cb98098439d95d2bff27bc771ba180e5857613ecc41f6b6e81e494782df9433a`). Label `tf.patches` is `4144696f21e3`.

### Upgrade from the Python recipe

- **Checkpoint.** Was [Vontra's MLX 4-bit conversion](https://huggingface.co/Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP).
  Now [azampatti's INT4-AutoRound](https://huggingface.co/azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound) at
  `1464274120d36a4d8fcaa934552334a7d83ce0fd` (top-5 experts, 4.8B active).
- **KV.** Was int8. Now FP8 by default (`KV_DTYPE=fp8`): lossy, about 98.8% top-1 agreement with bf16, about 1.8x the
  pool. `KV_DTYPE=bf16` is the exact cache. One 262,144-token sequence is 4.37 GiB in fp8 and 7.52 GiB in bf16. The
  FP8 format is adapted from MiaAI-Lab's GLM recipe patch `0038-glm-kv-fp8`.
- **N-gram table.** The SSD reader is gone. The FP8 table in the checkpoint's `ple-table/` loads with the weights.
- **Draft-language image.** Gone. `DRAFT_LANGUAGE` and `patches/languages/0010` are not applied. Javier
  ([jvr0x](https://github.com/jvr0x)) authored those lists
  ([#84](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark/pull/84)).
- **Image and video.** `VISION=1` by default, `VISION_URLS=0`, 50 images, 4 videos, 16,384 image tokens a request
  (at most 4,096 an image), 16,384 video tokens. Adapted from MiaAI-Lab's patches 0008 and 0009 and from TensorFold's
  vision code by Ash Hart and the TensorFold contributors. The helper is TensorFold's Python tree with transformers
  5.17.0, PyAV 19.0.1 and Pillow. FP8 KV and `--vision` run together.
- **Memory floor.** `TENSORFOLD_MEMORY_RESERVE_GIB=10`. `prepare.sh` and `start.sh` refuse a Spark with less than
  10 GiB `MemAvailable`. With vision on, the engine also keeps 2 GiB for the helper
  (`TENSORFOLD_VISION_WORKSPACE_MIB=2048`; the tower peaks around 0.9–1.7 GiB). A request that does not fit the pool
  (prompt plus `max_tokens`) is refused, not queued. Structured outputs (`response_format`, `guided_*`) are refused.
- **Streams.** `PARALLEL` is 8 (a cap, 1 to 16). On spark4 with FP8 KV and vision on, sequence memory was 30.22 GiB,
  which holds six full 262,144-token windows. A request that would not fit is refused. `TF_FLASHNEXT_PRODUCT_STREAMS`
  is 2.

### Fixed
- **A server exit under long load.** A CUDA graph capture, instantiate or upload that fails now leaves the round's
  result from its eager run in place (same bits), pauses graph captures for a while (64 rounds, doubling on repeated
  failures, up to 4096), and logs a warning. The server keeps serving. `TF_FLASHNEXT_GRAPH_LOG=1` logs the graph
  counts and a context-wide check before each instantiate. It is off by default. The two-Spark stack hit
  `cuGraphInstantiateWithFlags: CUDA_ERROR_NOT_PERMITTED` after about 15 minutes of heavy load; this server runs the
  same engine.
- **Requests that fill the window exactly were refused**
  ([#1](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold/issues/1),
  [#2](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold/pull/2), reported, diagnosed and fixed by
  [321sssrt-bit](https://github.com/321sssrt-bit)): admission counted the draft window against `--context`, so a
  prompt plus `max_tokens` equal to the window got `PromptTooLong`. The engine already keeps those rows beyond the
  window; admission now checks prompt + reply against `--context`.

### Added
- `tools/context_boundary.py` (by [321sssrt-bit](https://github.com/321sssrt-bit), from
  [PR #2](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold/pull/2)): full prompt/reply budgets
  succeed with drafts on and off, one token over the window returns HTTP 400.

### Earlier Zig boot

Engine `6eb39c1`, bf16 KV, text only, spark4: prose 63.3 / 95.4 / 118.5 / 148.6 tok/s at 1 / 2 / 3 / 4 requests.
Sequence memory on that boot was 33.28 GiB. The README's current tables are the later FP8 and vision boot.

## Python recipe, through 0.6.0

## [0.6.0] - 2026-10-02

Commit `22a3010` (#13). Images unchanged from 0.5.0.

### Changed

- A request without `max_tokens` now gets 32,768 tokens (`MAX_TOKENS`), not TensorFold's 4,096. A thinking reply
  could use all 4,096 before it answered and end with no content or tool call. The engine clamps the value to the
  room left in the stream's window, so the startup estimate is unchanged; a request's own `max_tokens` wins. Ported
  from #11 by [MovieMaker93](https://github.com/MovieMaker93).
- README: decode (prose and code) and prefill tables measured on TensorFold v0.6.1.

## [0.5.0] - 2026-10-02

Commit `78a14eb` (#12). TensorFold **v0.6.1** (`17c73e1`). Images `v0.6.1-797af1d9df4d` (`:latest`) and
`v0.6.1-f8a0b4cb702b` (`:languages`).

### Changed

- TensorFold v0.3.6.3 to v0.6.1. The nine patches become one, `0002-flash-next-v061`. Image input is now
  TensorFold's own Flash Next vision (upstream #146, adapted from this recipe's patch). The patch adds video, many
  images, copy drafts, SSD read-ahead, first token before the next draft, no MTP logits while prompts absorb,
  and 96 MiB request bodies.
- The image limit is set with `VISION_MAX_IMAGES` (`--vision-max-images`, default 50) instead of
  `TENSORFOLD_MAX_IMAGES`.
- `TENSORFOLD_PREFILL_ROWS` overrides TensorFold's own choice of prompt piece rows. The recipe sets 2,048 when the
  n-gram tables are on SSD, where TensorFold's 4,096-row pieces measured 10-30% slower from 5k to 16k tokens.
- Language image: the draft-vocabulary patch (`patches/languages/0010`) is rebased onto v0.6.1.

### Added

- From TensorFold v0.6.1:
  - A new conversation on a shared system prompt reuses it: a 31k-token one answered in 0.18 s instead of 14 s.
  - Forks resume from their shared prefix, and short prompts are admitted while a long one fills.
  - `/metrics` in Prometheus format, with vLLM's metric names.
  - `logprobs`, and tool-call arguments streamed as they are generated.
  - Tool-call values written in Python's spelling (`True`, `None`) decode to their schema type.
- `docs/v061.md`: the port and its measurements.

### Fixed

- README: the reserve section names `TENSORFOLD_MEMORY_RESERVE_GIB`, the setting TensorFold reads, instead of
  `TENSORFOLD_HOST_RESERVE_MIB`.

Measured against v0.6.0: identical tokens in 34 greedy replies, and prefill and decode within noise. Five concurrent
~236k-token prompts completed. The v0.5.0 and v0.6.0 ports that led here were never released.

## [0.4.1] - 2026-10-01

Commit `d88f37c`. Documentation only.

### Changed

- Credits link [MovieMaker93](https://github.com/MovieMaker93) to their GitHub profile.

## [0.4.0] - 2026-09-29

Commit `a3aa898` (#4). TensorFold v0.3.6.3. Images `v0.3.6.3-c1f5d72f8d16` and `v0.3.6.3-0e8d365c1178`
(`:languages`).

### Added

- Up to 50 images a request (`TENSORFOLD_MAX_IMAGES`; a chat's turns all count), sharing 16,384 tokens
  (`TENSORFOLD_IMAGE_TOKENS`), each at most 4,096. The tower encodes runs of whole images within one full-size
  image's scratch. Request bodies may be up to 96 MiB.
- Language draft vocabularies for MTP (de, fr, ja, pt, ru, zh), from
  [jvr0x](https://github.com/jvr0x)'s lists for the vLLM recipe. Opt-in as a second image,
  `tensorfold-qwen38:v0.3.6.3-languages`, which `start.sh` serves when `DRAFT_LANGUAGE` is set. Output is
  byte-identical. Measured: Chinese +29% / +32% (thinking off / on), Japanese +19% / +7%.
- `scripts/config.sh` reads `./.env` (`KEY=value` lines, parsed, never executed; the environment wins).

## [0.3.0] - 2026-09-29

Commit `856bb6b`. TensorFold **v0.3.6.3**. Image `v0.3.6.3-5f313914582d`.

### Added

- Image and video input (`--vision`, on by default): the checkpoint's own vision tower, interleaved 3-D rotary
  positions, and video as timestamped frame groups. Prompt chunks drop to 2,048 rows to make room for the tower,
  whose scratch is borrowed only while encoding, so the KV pool stays 5 x 262,144.
- `tools/visioncheck.py`.

### Changed

- TensorFold v0.3.6.2 to v0.3.6.3. Typed tool parameters are upstream (TensorFold #75), so that patch is gone and
  the speed patches are renumbered 0001-0007. Replies unchanged.

## [0.2.0] - 2026-09-29

Commit `4cd9956`. TensorFold v0.3.6.2. Image `v0.3.6.2-82e893ed2bcc`.

### Changed

- Default pool 5 streams x 262,144 tokens (1,310,720-token KV pool), up from 4. Measured: 119.3 tok/s aggregate
  prose decode with 5 concurrent requests, 27.0 per request.
- Qwen's thinking-mode sampling is pinned: temperature 1.0, top_p 0.95, top_k 20.
- `start.sh` does everything: it runs `scripts/prepare.sh` when needed (pulls the prebuilt image, else builds;
  downloads and checks the checkpoint), shows progress and the server's log, and runs a smoke test.
  `./start.sh restart` checks new arguments before it stops the running server.

### Added

- `CREDITS.md`, and `LICENSE` with TensorFold's notice for the patches.

### Fixed

- No Hugging Face token in the container or on command lines; no orphaned log follower.
- `HOST` is honoured by the readiness checks, and the disk check counts the image.
- Correct exit codes with `FOREGROUND=1`, and a start lock.
- The native SSD reader patch reads `errno` before locking.
- The tools run on Python 3.11 and take `API_URL`.

## [0.1.0] - 2026-09-29

Commit `7893602`. TensorFold **v0.3.6.2**. Image `v0.3.6.2-b3fd6cff9b72`.

### Added

- `start.sh` serves `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP` on one DGX Spark: 4 x 262,144 context,
  OpenAI-compatible API on port 8888. `stop.sh` stops it.
- Eight patches over TensorFold: typed tool parameters, live token counters, SSD read-ahead and a native SSD reader
  for the n-gram tables, tiled sparse-attention select, stream draft stats, configurable prefill rows (a port of
  TensorFold #40 by [MovieMaker93](https://github.com/MovieMaker93)), and copy drafts. Prefill ~1.7x, decode +4%,
  byte-identical output.
- `scripts/prepare.sh` builds the image and downloads the checkpoint; `scripts/publish-image.sh` pushes the image
  to GitHub Container Registry; `scripts/config.sh` holds every setting.
- `tools/bench.py`, `tools/needle.py`, `tools/toolcheck.py`.
- `.github`: Sponsors, issue and PR templates.

[1.0.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/releases/tag/v0.1.0
