# Runtime performance

**Immediate release priority:** make the documented Ollama-compatible text path
practical and establish at-least-Ollama performance before pursuing larger gains.
Use normal GPU residency with expert caching off as the baseline; the cache's
measured slowdown below is not an acceptable default speed tradeoff. Compatibility
changes (remaining-context Ollama replies and safe per-request context reloads)
do not themselves establish an inference speedup. Same-context requests keep their
worker/prefix fast path; changed contexts pay a real reload cost. Universal
throughput parity remains unverified.

The longer-term engineering target is **2–3× Ollama throughput** on representative
text workloads, with identical GGUF bytes, context, GPU placement and sampling.
This replaces the earlier 1.4× target; **neither target is achieved or guaranteed**.
Expert-cache priorities should improve reuse on repeated workloads, but learned
frequency alone does not prove faster inference or monotonic improvement. Measure
cold history, warmed history, and workload changes separately, including startup,
transfer bytes, misses/evictions, latency and throughput. Keep cache-off inference
unchanged and test unrelated workloads for regression. Separate model loading,
prompt processing, first-text latency, and decode speed. Faster HTTP responses are
not proof of a faster engine; repeatedly testing an identical cached prompt is not
proof of faster conversational inference.

## Current improvements

- Ordinary-attention text sessions can verify prompt/history token predictions
  in one native batch. Every returned token is still selected by the target
  model and existing sampler; guessed tokens are never replayed as answers.
  See the verified prompt-lookup measurements below.

- Cancellation-heavy edit prediction no longer automatically discards completed
  text prefill. With prompt caching enabled, ordinary-attention models checkpoint
  only successfully completed native batches. Cleanup retains that verified
  prefix and removes unfinished output, with exact native position checks.
  The next request still matches token IDs and refreshes its final prompt token.
  Failed decodes mark memory unsafe before the native call and require a full
  clear; unsupported truncation, images, recurrent/hybrid state and nonresident
  prefixes do not enter this reuse path. This is device-independent KV bookkeeping:
  GPU model/KV placement is preserved, not replaced with a CPU inference path.

- Text-only requests reuse the **longest common token prefix (LCP)** in KV,
  including changed suffixes and shortened prompts. A follow-up can also reuse
  the evaluated portion of the previous completed answer, but only where it
  exactly matches the new token IDs. Never reuse the unevaluated final sample,
  rejected drafts, or unfinished output. The final prompt token is evaluated
  again to refresh logits. Native residency and suffix-removal checks still
  gate reuse; images and recurrent/hybrid models do not enter this rollback path.
- Equivalent installed selectors resolve to a stable resident identity before a
  switch. Matching weights, projector, store, and configuration keep the existing
  worker/router/cache. The exact resident public name retains its fast path without
  a catalog scan. That name addresses the loaded snapshot until unloading/switching;
  an unfamiliar selector is resolved and checked, not blindly trusted as an alias.
- Native generation callbacks borrow UTF-8 stream deltas. Nonstream generation
  avoids allocating an owned string for each discarded callback; streaming owns
  the delta at the channel boundary, tries the writable queue first, and blocks
  only on backpressure.
- Temperature-zero generation **without a grammar** selects directly from borrowed
  logits, avoiding a per-token candidate-array copy. Strict comparisons preserve
  native greedy tie/NaN behavior, and the sampler accepts the selection exactly
  once. Grammar-constrained and non-greedy requests retain the sampler path.
  On ARM64 with NEON, the scan uses independent vector reductions while
  preserving the native first-maximum rule. An M5 microbenchmark of the same
  152,064-logit rows measured 432 µs for the old scan and 20.5 µs for the new
  scan. This is CPU selection time only, not model decode throughput.
  On Qwen2.5-Coder 7B Base with Metal and speculative decoding disabled,
  release before/after/before decode rates stayed around 20 tokens/s.
  All paired output hashes and token counts matched.
- Generation reuses the detokenized byte buffer across tokens rather than
  allocating a new buffer each step.
- For ordinary attention, reset first attempts **logical KV invalidation** and
  verifies native state is empty; failed/unsupported removal or recurrent/hybrid
  state uses the full-clear fallback. Clean state skips redundant clearing.
  Logical invalidation does **not** erase old KV bytes, free the context's KV
  allocation, reduce its reserved memory, or provide secure data erasure.
- Generation uses `with_swa_full(false)` rather than retaining full sliding-window
  attention (SWA) history solely to improve cache reuse. A prefix that has rolled
  out of native memory must be prefilled again. This preserves the bounded SWA
  memory policy; it does not promise every warm-prefix request a cache hit.

These remove unnecessary work. Model-free regressions establish the policies and
lifecycle behavior, **not a measured tokens/second improvement or native cache-hit
rate**. Separately, an opt-in native regression without the compact expert cache also passed on the already-installed
Mellum2-12B-A2.5B Base Q4_K_M GGUF using one CPU/pageable-mmap instance, context
512, batch/micro-batch 32, four threads, F16 KV, and flash attention off. It checked
exact greedy text/usage equality with caching on/off for identical, extended,
changed-suffix, and shortened prompts; real native prefix residency/removal;
logical versus full reset; shortcut versus native greedy selection; and
cancellation recovery. This is a short correctness test, not a representative
throughput benchmark, SWA rollover test, or bounded-RSS guarantee. The scoped
HTTP experiment below measures lma against the installed Ollama build; it does
not establish general engine parity or FreeToken parity.

## Local Ollama comparison — 2026-10-31

Apple M5, the same installed Mellum2-12B-A2.5B Base Q4_K_M blob
(`f30c7d928a39f5278b01f9c4a7d74ee2a88a24f887bb196a3033abe625a8381b`),
Ollama 0.40.12 and the current full-feature lma release build. Both used context
1024, four threads, batch/micro-batch 16, all GPU layers, F16 KV and flash off.
Native logs verified the same weight path, 29/29 offloaded layers, context,
batching and flash setting. Expert-cache mode kept original mmap expert sources
and used 1 GiB of compact GPU slots; it is not the same memory placement as full
residency. No total-RSS comparison was made.

The raw-text coding workload independently primed identical, extended and
changed-suffix prompt transitions. Three repetitions per engine produced 64
output tokens each. Loading/warming requests were excluded. These are **client
end-to-end token rates for warm-prefix requests**, not isolated decode speeds.
Engines ran sequentially on temporary isolated loopback ports, with no downloads.

Repeat run, reverse engine order and Ollama debug logging off:

| Workload         | Ollama tokens/s | lma, expert cache off | lma, 1 GiB expert cache |
| ---------------- | --------------: | --------------------: | ----------------------: |
| Identical prompt |           49.30 |                 51.43 |                   32.09 |
| Extended prompt  |           47.69 |                 49.68 |                   30.33 |
| Changed suffix   |           48.90 |                 50.66 |                   31.46 |

Cache-off lma was **3.6–4.3% faster** in this repeat; the 1 GiB expert-cache path
was **34.9–36.4% slower** than Ollama. Cache-off median first-text latency was
19.68 / 61.64 / 37.28 ms versus Ollama's 63.93 / 110.96 / 71.90 ms respectively.
Every measured workload produced identical output hashes and token counts across
engines and repetitions: **54 measured responses across both runs**.

The first run (Ollama first, debug logging on) measured cache-off lma at
69.61–71.22 tokens/s against 46.74–48.70 for Ollama. That larger advantage did
**not** hold in the reverse-order repeat. Timing variation and the logging/order
change prevent attributing the gap to one cause or claiming a stable 46–49%
speedup. Neither run covers cold prompts, long-context workloads, an optimized
flash-on configuration, oversized-model paging, or other models/hardware.

The cache-enabled workload uses local batches no larger than 16, so its slowdown
is present **without larger-batch CPU expert fallback**. Its final counters were
174,100 bundle hits, 123,556 misses, 123,296 evictions and 512,223,473,664 raw
source bytes copied. Those copies are not physical SSD-read measurements. The
small-cache transfer/admission path needs optimization; it is not currently a
resident-model speed upgrade. Profiling is needed to attribute its costs.

Local experiment scripts, logs and raw reports are in
`target/ollama-speed-check/` and `target/ollama-speed-check-repeat/` (untracked
artifacts). The bounded orchestration scripts start and clean up only their own
server process groups; `tests/benchmark.py` itself still never starts processes.

### Follow-up after Metal readback/upload changes

A later sequential run with the same model/settings, including borrowed Metal
source buffers and coalesced demand uploads, measured:

| Workload         | Ollama tokens/s | lma, cache off | lma, 1 GiB cache |
| ---------------- | --------------: | -------------: | ---------------: |
| Identical prompt |          66.755 |         70.922 |           33.297 |
| Extended prompt  |          64.485 |         68.790 |           31.332 |
| Changed suffix   |          66.748 |         69.983 |           32.662 |

All **27 measured responses** match output hashes, token counts and finish reasons
by workload. Cache-off ratios are **1.048–1.067×**, and cache-enabled ratios are
**0.486–0.499×**. Both engines varied substantially from the earlier run, so these
numbers do not isolate the gain from individual changes. They do **not** meet the
2–3× goal, and the cache is still a memory/reuse tradeoff, not a proven faster mode.
Artifacts: `target/ollama-speed-optimized/comparison.json` and adjacent logs/script.
These remain warm-prefix, short-output HTTP measurements, not general decode or
cold/oversized-model benchmarks.

The Metal changes memoize duplicate fusion checks within one encoder invocation,
avoid an extra small shared-buffer readback blit after producer synchronization,
and avoid empty command-buffer submissions. Expert uploads borrow existing model
buffer registrations rather than registering the same large mapping again. The
observed Mellum binding covers 7,324,434,432 source bytes; **1 of 28 layers retains
generic uploads**. Transfer planning batches available misses and publishes cache
identities only after completion; CPU routing and synchronization remain.

The native test suite, including shared readback reuse/offset coverage, passes
**26/26**. This does not resolve the documented 2 GiB fusion-normalized real-model
logit mismatch. At the time of those measurements, the n-gram helper was a
test-only prototype. The later verified integration below is separate from
expert-cache routing and does not resolve its documented limitations.

## 0.3.2 replacement-baseline check — 2026-11-01

A fresh sequential comparison used lma 0.3.2 and Ollama 0.40.12 on the Apple M5,
the same installed Mellum GGUF referenced above, context 1024, four threads,
batch/micro-batch 16, F16 KV, flash off and 29/29 GPU layers. **Expert caching was
off.** Native logs confirmed placement/context/batching; no CPU fallback was used.
Both engines used raw greedy requests, 64 output tokens and three repetitions of
each independently primed warm-prefix workload. This was repeated with engine
order reversed:

| Workload       | Ollama first: Ollama / lma tokens/s | lma first: Ollama / lma tokens/s |
| -------------- | ----------------------------------: | -------------------------------: |
| Identical      |                     64.838 / 69.316 |                  66.616 / 70.109 |
| Extended       |                     61.528 / 66.494 |                  66.376 / 68.391 |
| Changed suffix |                     63.705 / 67.186 |                  66.321 / 69.337 |

All **18 paired comparisons (36 measured responses)** matched output hashes,
token counts and finish reasons. The measured client end-to-end advantage was
**3.0–8.1% across the two orders**. This supports at-least-Ollama performance for
this narrow baseline, not statistical significance, a new kernel speedup, or
universal parity. It does not cover default batch/context settings, long/cold
prompts, reasoning/chat/tool workflows, flash-on tuning, other models, or paging.
Earlier experimental-cache performance/correctness limits remain unresolved.

The same owned lma test host successfully loaded with `options.num_ctx:2048`,
then reloaded to 1024 before benchmarking; `/api/ps` and native logs agreed.
Only isolated test servers/children were started/stopped, one engine at a time;
the user's existing Ollama service was neither reconfigured nor stopped. No
weights were downloaded/copied. Scripts, native logs and JSON reports are local
untracked artifacts under `target/ollama-baseline-032/` and
`target/ollama-baseline-032-reverse/`.

## Completed-answer KV reuse

An isolated release A/B on Apple M5 used identical Qwen2.5-Coder 7B Base GGUF
weights, 29/29 Metal-offloaded layers, context 4096, batch 512, micro-batch 128,
F16 KV, flash attention auto, and greedy sampling. Three raw coding prompts
of 1,559 tokens each generated 256 tokens. Each follow-up appended that answer
and a short new instruction, then generated 64 tokens. The processes used
separate loopback ports, ran sequentially, and did not touch the resident server.

| Client-observed median | Prompt-only reuse | Completed-answer reuse |
| --- | ---: | ---: |
| Follow-up time to first text | 685 ms | 127 ms |
| Follow-up total time | 1.98 s | 1.42 s |
| Fresh prompt time to first text | 3.66 s | 3.68 s |
| Fresh prompt decode rate | 44.9 tokens/s | 44.2 tokens/s |

All six pairs matched output hashes and prompt/completion token counts.
The follow-up gain comes from skipping repeated prefill, not from faster
decoding or different sampling. These are dense-model loopback measurements,
not T3 transport timings or evidence of FreeToken or MoE throughput parity.

## Diagnose slow edit predictions

Set `LMA_TEXT_TIMINGS=1` before starting the server (PowerShell: `$env:LMA_TEXT_TIMINGS = '1'`). Use the same model and server options as the slow session. The `[text_timing]` lines report the complete request token count, reused and newly evaluated tokens, prefix cache work, native prefill, output count, and generation time without logging prompt or output contents. `total_ms` measures native generation work, not HTTP admission, model loading, network, or editor debounce. Failed or cancelled requests may not emit a completed phase line.

Check startup logs for the actual device and layer placement. If `cache_ms` dominates, compare with `-ps 0` to disable extra snapshots without disabling active-prefix reuse. A small current file does not bound the number of tokens an editor sends.

## 0.3.5 Zeta/edit-prediction cancellation path

The previous cancellation cleanup reset all generation KV, even when a complete
prompt—or several complete prefill batches—had already been evaluated. A client
that repeatedly cancels and resubmits related edit prompts could therefore repay
most of its prefill cost. The checkpointed cleanup above preserves only native
state proven safe for the next token-prefix match; generated answers are never
replayed or trusted as cache entries.

Focused native regressions passed using a **155,328-byte random, untrained Llama
fixture** on both CPU and Apple M5 Metal. They compare exact greedy text/usage with
clean prefill, cancel after two completed 32-token batches, verify the retained
64-token native range, remove an unfinished output suffix, and repeat cleanup.
The existing full native prefix/reset/greedy regression also passed on this
fixture. Model-free tests cover disabled caching, empty/nonresident/SWA prefixes,
recurrent/hybrid state, failed decode trust and inexact/failed suffix removal.

Generate the fixture only at a new path in an existing directory:

```sh
python3 -B tests/tiny_llama_fixture.py NEW_FIXTURE.gguf
LMA_TEST_TEXT_GGUF=NEW_FIXTURE.gguf LMA_TEST_TEXT_GPU_LAYERS=999 \
  cargo test --offline --locked --no-default-features --lib \
  real_native_cancelled_prefill_and_output_preserve_verified_checkpoint \
  -- --ignored --test-threads=1 --nocapture
```

The pinned wrapper enables Metal on Apple Silicon even without the root `metal`
feature; verify native offload and KV-buffer logs rather than inferring placement
from flags. CPU correctness can be checked with `LMA_TEST_TEXT_GPU_LAYERS=0`.
The synthetic fixture is **not** evidence of Zeta quality, production-model speed,
or 2–3× Ollama throughput. Kernel compilation/warmup makes its diagnostic timings
unsuitable for a performance claim. No second large model or user-server restart
is needed for this regression.

### Resident-only OpenAI cancellation benchmark

`tests/benchmark_edits.py` targets `/v1/completions`, preserving exact UTF-8 edit/FIM
prompt files without templates or marker rewriting. Its default is a network-free,
human-readable plan; `--run` performs real generation. It never loads/unloads a
model, starts a process, sends context overrides or changes keep-alive. Exact
model identity and context must already match `/api/ps` (available with `all` or
`ollama`; use `all` to expose both inventory and OpenAI generation). Ports and
model names below are examples—use your actual resident host:

```sh
python3 -B tests/benchmark_edits.py \
  --base-url http://127.0.0.1:11438 --model Zeta2.1:8B --context 4096 \
  --prompt-file BASE_PROMPT --next-prompt-file NEXT_PROMPT --runs 3
# Add --run to measure; --output NEW_REPORT.json writes exclusively.
# --json explicitly selects JSON stdout; no prompts/output text/keys are saved.
```

Each pair compares a fully consumed base completion followed by the target against
closing the base SSE connection after its first visible text delta and immediately
requesting that same target. Conditions alternate order between repetitions.
Priming is excluded from target medians; TTFT and total latency are distinct.
Hashes, usage and finish reasons must match before descriptive ratios are shown.
A disconnect is not proof of native cancellation: short output may already have
finished. These are warm repeated workloads, not isolated/cold KV measurements.
Busy/errors abort without unbounded retry; no model-load permission is implied.
The benchmark has model-free timing, framing, privacy and lifecycle tests.

For the user's fresh 1,288-token Zeta request, the reported baseline is roughly
2.2 seconds of prompt processing plus 1.4–1.5 seconds of generation. That report
has not yet been reproduced with the exact Zed payload by this change. Read-only
inspection confirmed the resident 0.3.3 host uses Zeta's dense Llama architecture,
33/33 Metal-offloaded layers, context 4096, batch 512, micro-batch 128, flash
attention enabled and 512 MiB of Metal KV. Therefore neither a missed GPU switch
nor the checkpoint fix establishes the requested **one-second fresh-prompt
end-to-end target**. Larger batch tuning was already reported unsuccessful; no
setting is changed merely to make that claim. The running user host is not
restarted by tests/builds, and its old binary does not receive source changes
until a deliberate restart.

A production Zeta before/after measurement with the representative request, an
explicit output budget, and a matched-GGUF Ollama comparison remain necessary.
That checkpoint change alone does not establish the 2–3× goal or fix
expert-cache transfer costs. The subsequent prompt-lookup integration is
measured separately below.

## Verified prompt-lookup decoding — 2026-11-08

The decoder now proposes up to seven tokens from bounded, in-memory prompt and
generation history. It evaluates the selected token and the proposed suffix in
one native batch, then runs the existing sampler against each causal logit row
in order. Only a token selected by that sampler can be returned. A mismatch
removes the unverified suffix before evaluating the correction. Failed native
rollback replays the verified prefix and disables prediction for that session.
Two early misses temporarily back off to ordinary single-token decoding.
Verification is bounded to one physical batch, including the already-selected
token. Physical batches smaller than three tokens use the ordinary path.

History is limited to 32,768 tokens and is not persisted. Candidate lookup does
not cross record boundaries. Native prefix reuse must be enabled; images,
recurrent/hybrid models, non-causal attention, grammar constraints, diagnostic
logprobs, experimental expert caching, and single-token physical batches retain
the ordinary path. Set `LMA_DISABLE_SPECULATION=1` before starting the host to compare
against the ordinary decoder. Temperature, sampling order, output budgets, stop
strings, and editable regions are preserved.

An Apple M5 release comparison used the same full-feature binary with prediction
disabled and enabled: Zeta2.1 8B Q4_K_M weights, context 4096, batch/micro-batch
512/128, four CPU threads, all GPU layers, Flash Attention, F16 KV, temperature
0.2, and seed 42. Prefixes were primed; loading was excluded. These are short,
warm-prefix HTTP workloads, not cold-model or general throughput guarantees.
Baseline and optimized raw text hashes, usage, and finish reasons matched in
all 16 paired requests across temperatures 0 and 0.2.

| Workload | Baseline first generation | Optimized first generation | Optimized repetition |
| --- | ---: | ---: | ---: |
| Marked C++ edit, 40 output tokens | 1.60 s | 1.07 s | 0.50 s |
| Rust edit, 55 output tokens | 2.20 s | 0.66 s | 0.51 s |
| New function, 96 output tokens | 3.84 s | 2.93 s | 0.74 s |
| Short completion, 29 output tokens | 1.16 s | 0.79 s | 0.35 s |

A separate changed-prompt test retained a 512-token budget and three editable
regions. Its 157-token response had matching raw text, usage, and finish reasons
across all conditions. Median target completion time over two repetitions fell
from 6.37 s to 2.21 s after a completed prime, and from 6.42 s to 2.25 s after a
client-disconnected prime. Initial visible text remained approximately 0.16 s
and 0.20–0.21 s respectively; the improvement is generation completion time.
Priming and loading are excluded, and the workload reuses warm history.

Repetition can reuse history as prediction hints, but still runs native
verification. New text with few useful matches benefits less. Batching can
change floating-point rounding; equality on these cases is not a promise of
bitwise equivalence for every model, backend, or seed.

The opt-in native regression compares exact token IDs and text/usage at
temperatures 0, 0.2, and 0.8, including deliberately wrong predictions, output
limits, stop strings, diagnostic fallback, and cancellation recovery. Use a
locally installed test model or the untrained fixture documented above; the
fixture checks correctness and native-call reduction, not language quality or
production speed.

For changed-prompt/cancellation measurements with unchanged multi-region scope:

```sh
python3 tests/benchmark_edits.py --model "$LMA_MODEL" --context 4096 \
  --prompt-file tests/fixtures/edit-base.fim \
  --next-prompt-file tests/fixtures/edit-next.fim \
  --max-tokens 512 --runs 3 --run
```

## Reproducible HTTP comparison

`tests/benchmark.py` uses Python's standard library and the raw streaming
`POST /api/generate` contract implemented by lma and Ollama. It does not start
processes, invoke inference subprocesses, download weights, unload models, or send
`keep_alive` overrides. Ordinary server expiry policies still apply.

Prepare one local text file and use that exact file for both engines. Use the same
GGUF file hash/quantization and verify context, batch, micro-batch, threads, flash
attention, GPU placement, KV type, and build features independently. Record these
in `--notes`; the script cannot infer or enforce all backend settings. Do not run
two large engines concurrently on a memory-limited machine.

Example command shape (replace `MODEL`, `PROMPT_FILE`, and result filenames):

```sh
# Network-free plan. No model/server access without --run.
python3 -B tests/benchmark.py \
  --base-url http://127.0.0.1:8080 --model MODEL --label lma \
  --prompt-file PROMPT_FILE --context 4096 --max-tokens 128 --runs 3

# Run only against a model already resident on this server.
python3 -B tests/benchmark.py \
  --base-url http://127.0.0.1:8080 --model MODEL --label lma \
  --prompt-file PROMPT_FILE --context 4096 --max-tokens 128 --runs 3 \
  --run --output lma-result.json

# After manually arranging the same model/settings in Ollama, run sequentially.
python3 -B tests/benchmark.py \
  --base-url http://127.0.0.1:11434 --model MODEL --label ollama \
  --prompt-file PROMPT_FILE --context 4096 --max-tokens 128 --runs 3 \
  --run --output ollama-result.json
```

Without `--allow-load`, the exact model name must appear in `/api/ps` **and its
`context_length` must be a known positive JSON integer equal to `--context`**.
Missing, null, malformed, or mismatched context fails before any generation request;
otherwise sending `num_ctx` could silently cause a reload/reconfiguration. The
script does not guess aliases. Every supplied `model` field in generation frames,
including priming and terminal frames, must match the requested exact name. Omitted
response identities are accepted, not treated as independently verified identity.

`--allow-load` explicitly permits requests despite unknown/different resident
context, or for a nonresident name confirmed in `/api/tags`. Loading/reconfiguring
can evict another resident model according to the server's policy, so only use that
option when you intend the lifecycle change. This opt-in does not prove the server
honors `num_ctx`; verify effective settings separately. Preflight is a snapshot,
not a reservation: keep other clients and model/context changes out of the run.
Reports are created exclusively and cannot overwrite an existing result. `--api-key-env NAME` reads a
key from that environment variable without saving it. Remote URLs require
`--allow-remote` because generation sends prompt text to the server; redirects and
environment proxies are disabled.

Each repetition independently primes the base before **each** measured transition:
base → identical, base → extended, and base → changed suffix. The request order is
`prime(base), measure(identical), prime(base), measure(extended), prime(base),
measure(changed_suffix)`: three unmeasured priming requests and three measured
requests per repetition. Priming uses the same generation options and can leave
generated suffix tokens in native state; it is not a prefill-only operation. Only
the measured requests enter samples and summaries. Reports retain prompt/output
hashes rather than their text. These are **warm-prefix workloads**, not guaranteed
cold-cache runs or verified cache hits. No cache flush is performed. The
deterministic raw request uses temperature 0, top-p 1 and seed 42, avoiding
chat-template differences. Check output hashes and
counts: different output lengths, tokenizers, EOG behavior, model artifacts, or
backend defaults can invalidate a simple speed comparison.

### Metric definitions

- **TTFT:** client request start to the first nonempty `response` text frame—not
  headers, empty lifecycle frames, or thinking metadata. No text means `null`.
- **End-to-end tokens/s:** server-reported output token count divided by client
  request-to-terminal-frame elapsed time. This includes prefill, transport and any
  model loading. It is **not isolated decode throughput**; token counts may include
  an EOG sample that is not visible text.
- **Reported prompt tokens:** `reported_prompt_tokens` preserves the server's
  `prompt_eval_count`; it is not a measured cache-miss count. Current lma reports
  the full **logical** prompt length even when a prefix is reused, not the number
  of tokens actually evaluated in prefill.
- **Server phase rates:** reported count/duration ratios, calculated only when the
  server supplies positive `prompt_eval_duration` / `eval_duration` values (in
  nanoseconds). Missing durations remain `null`; zero durations yield no rate.
  Current lma supplies neither phase duration, so its phase rates remain `null`.
  A supplied duration alone does not establish that a prompt count represents
  evaluated/cache-miss tokens. Verify each backend's count and timing semantics
  before interpreting these ratios as prefill/decode throughput. Do not divide
  lma's logical prompt count by TTFT or total elapsed time and call it prefill speed.
- **Distinct outputs:** number of output hashes within each workload, useful for
  spotting cache/output instability. Numerical backend differences can also change
  greedy output; hashes alone do not identify a bug.

Timeouts bound socket I/O and check elapsed time between frames; they are not a
hard process watchdog against a peer that trickles an unfinished frame. Use an
external process timeout if benchmarking untrusted servers. Generation streams
and metadata have byte limits; incomplete/error streams fail instead of producing
successful-looking benchmark records. Reports include resident metadata and notes,
which can contain local paths; inspect them before sharing.

## SSD and mmap limitations

The opt-in NSS flag `--memory-fallback mmap` (root hosting: `-mk mmap`) is a **CPU/pageable weight-mapping fallback**,
not SSD-native inference. With requested GPU layers, a recoverable initialization
failure permits one retry with model, KQV/op, and projector GPU offload disabled;
with zero GPU layers, it selects CPU/pageable mmap directly. Weight locking is
disabled. The OS controls file-backed page residency and eviction. This fallback
alone does not enable the compact expert cache described below. There is no
application-managed SSD KV cache, asynchronous expert prefetch scheduler, or
guaranteed RAM/VRAM fit. Context/KV, compute, and projector allocations still need
memory.

File-backed weight paging is distinct from anonymous-memory swap. lma does not
configure OS swap, turn SSD capacity into GPU memory, or guarantee that an oversized
model will load or run. Heavy page faults can make generation extremely slow even
on a fast SSD; an OOM-killer termination or native abort cannot be rescued by the
retry. Distinguish resident steady-state measurements from loading and page-fault
costs rather than presenting mmap as a throughput optimization.

## Compact GPU/CPU expert cache: memory/performance tradeoff

NSS flag `--expert-cache-mib N` (root hosting: `-e N`) is a separate opt-in feature, **disabled by default**, with
an explicit range of **1..1048576 MiB**. It uses native vendored llama.cpp changes:
persistent compact expert tensors per layer, synchronous demand uploads/copies
from the original mmap GGUF, and frequency-biased LRU slot replacement.
When GPU is requested, single-token expert `ggml_mul_mat_id` kernels read compact
GPU weights with remapped slot IDs; explicit `--gpu cpu` uses CPU slots/kernels.
Routing probability lookup retains original expert IDs. Complete routing weights
and normalization are expanded before cache preparation, preserving normal Metal
routing fusion; production lookup does not use prep-validated IDs. External
expert selections are rejected. GPU SILU prefill with **2..16 local tokens** now
uses batched routing and capacity-safe sequential GPU expert tiles. Tile capacity
is `min(16, n_slots / top_k)`, or 16 when the full expert set fits. Each admission
depends on the previous completed GPU output before slots can be overwritten;
outputs use balanced concatenation, with coherent projection-bundle evictions
and the same frequency bias. Larger (>16) and empty local views still use mmap
CPU expert matmuls. This is not an mmap-only fallback and does not download or
create converted/on-disk weights.

```sh
lma nss serve --path existing.gguf --expert-cache-mib 1024 --gpu cpu
# GPU-enabled build: explicitly keep local prefill <=16 for GPU expert tiles:
lma nss serve --path existing.gguf --expert-cache-mib 1024 --gpu all --ubatch-size 16
```

The initial allowlist is `qwen2moe`, `qwen3moe`, and `mellum`, using ordinary
contiguous separate up/gate/down or fused gate_up/down expert projections without
expert biases or sidecar scales. Causal text generation only: one live context per
model, one sequence, no embeddings, projectors, or adapters. Requested batch and
micro-batch sizes are preserved, not forced to 1. Placement is local to each
expert operation: single-token views retain the slot/decode path, SILU views of
2..16 tokens use bounded GPU tiles, and >16/empty views use CPU/mmap experts.
A larger requested micro-batch may still have smaller local views. Explicit CPU
cache mode is unchanged. To keep local prefill <=16, **explicitly choose root
`-mh 16` or NSS `--ubatch-size 16`**; this is not an automatic override. Longer
prompts within the context limit span multiple native 16-token micro-batches;
the bound is local, not a total prompt-length limit.
`--gpu all` is not proof of all-GPU execution: routing/top-k preparation remains
synchronous CPU work, even with real GPU expert math. With a 1 GiB cache, GPU
micro-batch-32 short prompts (all local chunks <=16) and micro-batch-16 long
prefill pass. **A 2 GiB normal-fusion run fails short prompt B before the long
case**, while its fusion-disabled diagnostic is bitwise exact throughout. This
larger-cache fusion-related drift remains unresolved. Neither bounded batching
nor 26 passing native CTests establish universal GPU-prefill/offload parity,
32-local-token GPU expert batches, or measured speed parity.

### What to measure

- **Budget versus allocation:** startup reports `budget_bytes` and
  `allocated_bytes`. The latter is the actual persistent compact expert backend
  device slot allocation, including backend alignment/tail padding and Metal
  buffer page rounding, and cannot exceed the
  budget. At least top-k bundles must fit in every layer. A smaller budget fails
  with `minimum aligned bundle bytes` in native logs rather than silently
  increasing the allocation. The CLI's numeric range is not a model-fit promise.
- **Memory outside the budget:** source mmap and OS page cache, dense/shared
  weights, KV/context, graph metadata/workspaces, routing metadata, and allocator
  overhead. **Graph reservation includes worst-case 16-token stream expansion;
  metadata and workspace allocations can increase outside the GPU slot budget.**
  On Apple Silicon, GPU allocations share unified memory with CPU/system use;
  they do not provide independent extra RAM. Measure total RSS, device allocations,
  system memory pressure, and file-backed residency separately. Copying another source
  expert may fault in more pages; those pages can remain OS-resident alongside
  compact copies. There is no `DONTNEED` reclamation or hard RSS ceiling.
- **Cache traffic:** after each generation request, logs report cumulative bundle
  hits, misses, evictions, and `source_bytes_copied`. Use before/after differences
  for a request or interval. These are bundle events, not token counts, projection
  counts, physical disk reads, or prompt-prefix hits. Bounded GPU prefill now
  contributes slot counters and routing-history counts, not just decode.
  > 16-token CPU fallback operations still bypass slot preparation and those
  > counts. A miss can copy from pages
  > already in RAM; a cache hit is not an SSD-throughput measurement.
- **Latency and throughput:** separate load, prefill/TTFT, and decode. More slots
  can reduce copies and eviction at the cost of device memory, but they do not
  remove >16-token CPU fallback, synchronous CPU routing/top-k preparation,
  CPU/GPU transfers, or synchronous upload costs. There is no predictive or
  asynchronous prefetch, measured GPU-prefill speedup, or SSD-speed guarantee.

### Controlled cache-on/cache-off comparison

Use one **already-existing compatible GGUF** and run engines sequentially, not
concurrently on a memory-limited machine. No new downloads or weight copies are
needed. Keep GGUF bytes, prompt/tokenization, output limit, greedy sampling,
context, threads, batch, micro-batch, flash attention, KV type, and verified dense
placement identical. Compare cache off (omit the flag) versus cache on with the
same requested batch/micro-batch sizes; there is no micro-batch-1 requirement.
For a token-at-a-time diagnostic, explicitly set NSS `--ubatch-size 1` (root
`-mh 1`) in **both** runs and report it separately from ordinary batched prefill.
For bounded GPU-prefill measurements, explicitly set `--ubatch-size 16` (root
`-mh 16`) in both runs; the runtime does not apply it automatically. Record
local expert-operation sizes and CPU fallback for >16-token views rather than
attributing every timing difference solely to slot reuse.

Disable prompt-prefix reuse in both runs with `--no-prompt-cache` when isolating
expert reuse. For conversational measurements, keep prefix reuse configured the
same and report it independently. Record the first request after model load and
repeated warm requests separately, including per-request counter deltas, output
hashes/counts, TTFT, end-to-end time, memory, and page-fault/storage observations.
Reloading restores frequency history and may warm up to 64 MiB of hot bundles;
it does **not** reset the OS file cache. Isolate `LMA_EXPERT_CACHE_DIR` for a fresh
history when comparing cold application caches; do not
call such a run cold-SSD without independent evidence. Increasing budgets also
requires a model reload, so repeat the same workload and warmup for each budget.

The HTTP harness above can record client timing/output evidence, but does not
collect expert counters, RSS, page faults, or isolated lma prefill/decode timing;
retain server logs and independent observations alongside it. See the
[expert-cache guide](expert-cache.md) for lifecycle and exact counter semantics.

**Latest reported validation boundary:** sequential Mellum2 Base Q4_K_M runs
with all-GPU request `999` and a 1 GiB cache passed **GPU micro-batch-1 decode**:
exact raw text/usage/finish, final-logit bounds unchanged at
`1e-2 + 1e-3*abs(reference)` and normalized RMSE `<= 1e-3`. Normal fusion is
still enabled, so logits are not bitwise equal (max abs `0.003628254` and
`0.003098965`; normalized RMSE `0.000228704` and `0.000150378`). A diagnostic
with genuine `GGML_METAL_FUSION_DISABLE=1` on both paths made every final logit
bitwise identical; it is not a production workaround. The root cause was cache
admission interposing in routing, corrected by completing routing before prep.

**1 GiB bounded-prefill short-prompt regression passes:** GPU micro-batch 32 versus
the all-GPU reference passes unchanged tolerances after bounded GPU expert
prefill. Run A: max abs `0.0026488304`, normalized RMSE `0.000126679`; B:
`0.003186226`, `0.000188306`. All local prompt chunks were <=16 tokens, so this
is **not** support for entire 32-local-token GPU expert batches. >16 local tokens
still use CPU fallback. The historical CPU-prefill comparison failed (max abs
`1.2669526`, normalized RMSE `0.0689628`); CPU micro-batch-32 full-model checks
passed exact logits.

**1 GiB micro-batch-16 long prefill also passes:** enabling
`LMA_TEST_EXPERT_CACHE_LONG_PROMPT=1` adds a sentence repeated four times,
producing >32 tokens across multiple native 16-token micro-batches. Raw text,
usage and finish reason are exact; unchanged logit bounds pass. The long case
had max abs `0.002730608` and normalized RMSE `0.000216652`.

**2 GiB normal-fusion validation fails:** the additional GPU micro-batch-16
short + long run fails on **short prompt B before reaching the long case**, with
max abs `0.096595764` and normalized RMSE `0.00848751`. The same 2 GiB suite with
`GGML_METAL_FUSION_DISABLE=1` passes **bitwise exactly in every case, including
the long prompt**. This is a diagnostic, not a production workaround. The
larger-cache fusion-related drift is **unresolved**; no test threshold was
relaxed and fusion is not globally disabled. The final 26 passing native CTests
and the backend view-placement fix do not close this separate real-model
conformance gap. Verified 1 GiB cases are not universal
GPU-prefill/offload parity.

GPU slots allocated `1,073,709,056` of `1,073,741,824` budget bytes. Repeating a
one-token request added 224 hits without new copies/misses/evictions. GPU history
reload restored exact counts, warmed `66,834,432` bytes (<64 MiB), and preserved
output. After the backend view-placement fix, **full-feature 1 GiB GPU
micro-batch-16 long-prompt and history reruns pass**; GPU history again warms
`66,834,432` bytes. See [detailed evidence](expert-cache.md#latest-reported-real-model-evidence).
These are correctness/reuse checks, **not speed measurements**. Latest full-feature
release **CLI and desktop builds both pass**; installed binaries are unchanged.
No global GPU parity, GPU-prefill speedup, bounded RSS, SSD speed, or cross-engine
speed parity is established.

## FreeToken is a separate target

[FlashML FreeToken](https://github.com/FlashML-org/FreeToken) documents an
NVIDIA-oriented oversized-MoE runtime with expert caching, CPU/GPU co-execution,
semantic-anchor checkpoints and its own FTW format. For Apple Silicon the
comparison target is [FreeToken-metal](https://github.com/FlashML-org/FreeToken-metal).
lma currently uses
GGUF/llama.cpp, including Metal on Apple Silicon. Whole-model CPU mmap fallback
is **not expert caching**. The separate compact GPU/CPU expert-slot cache is
implemented, with bounded GPU SILU prefill through 16 local tokens and CPU/mmap
fallback for >16-token or empty local views. It is not
semantic-anchor checkpointing, FTW support, or FreeToken feature/performance parity.

The HTTP harness currently targets the shared lma/Ollama raw endpoint; it does not
claim FreeToken protocol support. A FreeToken comparison needs supported hardware,
a compatible model/quantization and an explicitly matched workload. Its published
performance claims are not measurements of this repository.

## Model-free regression checks

```sh
cargo test --offline --no-default-features --lib
python3 -B -m unittest discover -s tests -p 'test_benchmark.py'
```

The native cache's [model-free test sources and build instructions](../vendor/llama-cpp-sys-2/llama.cpp/docs/expert-cache.md#model-free-native-tests)
cover synthetic separate/fused expert graphs, original-ID weighting, reuse/LRU,
aligned budgets, context leases, malformed routing, and Q4_0 byte/stride
preservation. Rust tests cover CLI/config policy and the binding plumbing. These
also cover bounded frequency warmup and empty routing. The updated Metal routing
regression requires actual fusion on both paths (reported counts **32/32**, zero
weight/weighted-output error). The **final full native suite passes all 26 CTests**:
all **22 GPU graph configurations** plus CPU cache, Metal, C API and CPU graph,
with **no skips or timeouts in 271.9 seconds**.
Expanded synthetic all-GPU-reference coverage through 16 local tokens includes
multi-token tile capacity (>1), fused weights, full-cache residency, the 16-token
boundary, and 17-token CPU fallback. Observed maximum absolute difference was
**0**, with the `1e-6` bound unchanged. The older CPU-prefill-reference cases are
historical, not the scope of the new bounded-prefill all-GPU comparisons. Four
added fused-weight cases cover >16-token CPU fallback and empty outputs with
fusion on/off. GPU-op assignment now skips `VIEW`, `RESHAPE`, `PERMUTE` and
`TRANSPOSE`, allowing CPU-backed views to transfer before GPU consumers. These
synthetic passes and the backend view-placement fix do **not** resolve the
separate 2 GiB normal-fusion real-model failure reported above. A byte comparison
against the original cached crate confirmed that upstream cache-off routing
ordering remains unchanged; this is not a broad performance/parity result.

Used empty ggml chunks now get at least one byte of backing, avoiding a
double-allocation assertion caused by NULL data with a non-NULL buffer. CPU
regressions cover shared empty inputs/views and repeated allocation/compute.
The previous intermittent graph-allocation timeout **did not recur** in the final
26-test run, but the empty-chunk bug is **not its proven root cause**. GPU cases
run in fresh processes.

Final model-free validation passes **508 Rust library, 56 CLI and 56 desktop-state
tests**. Latest full-feature release **CLI and desktop builds both pass**;
installed binaries are unchanged. None of these checks establishes a throughput
improvement.

The ignored native prefix/reset regression below is separate from expert-cache
validation. It explicitly loads one installed model and never
contacts Ollama's daemon or downloads weights. Run it alone when memory permits:

```sh
LMA_TEST_OLLAMA_MODEL=YOUR_INSTALLED_TAG cargo test --offline --no-default-features \
  --lib runtime::inference::native_tests::real_native_text_cache_reset_and_greedy_parity \
  -- --ignored --exact --test-threads=1 --nocapture
```

Alternatively set `LMA_TEST_TEXT_GGUF` to an existing text GGUF, not both variables.
It uses a cooperative 120-second deadline; native loading/decode cannot be
preempted by that closure. Tests on other architectures, GPU paths and rolled-out
SWA prefixes, plus controlled phase/throughput measurements, remain necessary.
Batch, KV and thread tuning should follow those measurements—not larger
allocations or changed sampling defaults chosen solely to improve a benchmark
number.

## 0.3.6 Apple M5 Metal decode & lossless speculation optimizations

On Apple M5 (`MTLGPUFamilyApple10` / `MTLGPUFamilyMetal4`, 10 GPU cores, 16 GiB unified memory, macOS Low Power Mode enabled on AC power), per-op GPU profiling showed single-token decode on dense 7B–8B `Q4_K`/`Q6_K` models is ~98% GPU-bound and ~95% `MUL_MAT`, with single-token `Q4_K` matvec already at 98–99% of raw `uint4` memory load bandwidth, while multi-token verification batches (`n=2` and `n=9..16`) suffered steep stalls (`n=2` ran `mul_mv` twice; `n=9..16` fell back to `RT=2` `simdgroup_float8x8` generic dequantization).

### Changes implemented
- **Metal graph concurrency & residual fusion** (`ggml-metal-common.*`, `ggml-metal-fusion.cpp`, `ggml-metal-device.*`, `ggml-metal-ops.cpp`):
  - Fixed off-by-one half-open memory-range overlap (`mr.p1 > cmp.p0` instead of `>=`) to stop false GPU barriers between adjacent non-overlapping tensors (e.g., `ROPE Qcur`/`Kcur`).
  - Enabled `MUL_MAT + ADD` residual fusion for `Q4_K`/`Q6_K` at `n=1`, `n=2`, and `n=9..16`.
- **New Metal kernels** (`kernels/mul_mv.metal`, `kernels/mul_mv_mma.metal`, `kernels/mul_mm.metal`):
  - Coalesced `Q6_K` single-token matvec (`packed_uchar4` alignment-safe loads, hoisted `-32*sumy`) plus fused residual-add variants for `Q4_K`/`Q6_K`.
  - Coalesced 2-vector (`n=2`) `Q4_K`/`Q6_K` kernels (`kernel_mul_mv_*_n2[_add]`) reading weights once per pair of tokens.
  - Metal 4 Neural Accelerator small-batch `Q4_K` kernel (`kernel_mul_mm_small_q4_K_f32[_add]`, `32×16, NK=64, NSG=4`, `mpp::tensor_ops::matmul2d` + `cT.load()` fused residual add) for `n=9..16`.
  - Specialized double-buffered `Q6_K` `RT=2` MMA kernel (`kernel_mul_mv_mma_q6_K_f32<NT, 2>`, `nsg <= 4`, `packed_ushort2` alignment-safe loads).
- **Lossless speculative decoding** (`src/runtime/speculation.rs`, `src/runtime/inference.rs`):
  - Added O(1) incremental live token indexing (`begin_record`/`push_live_token`) so repetitions within the current turn are drafted immediately.
  - Added hierarchical `6-gram → 4-gram` lookup (disambiguating repeated 4-grams without adding noisy 3-gram misses on novel prose).
  - Raised `MAX_DRAFT_TOKENS` from `7` to `15` (targeting one `n=16` Metal 4 tile), enabled 1-token drafts (`n=2`), and enabled immediate re-drafting after partial-acceptance rejections (`accepted >= 1`) while keeping a 16-token miss cooldown.

### Interleaved A/B measurements (`0.3.5` vs `0.3.6`, Apple M5, Low Power Mode, `max_tokens=128`, `temperature=0`, `seed=42`, 2 alternating rounds)

Every paired run below matched SHA-256 output hashes and exact completion token counts (`128/128`) across both `0.3.5` and `0.3.6` and across `LMA_DISABLE_SPECULATION=1` vs default mode. Because Low Power Mode scales GPU clocks under sustained load, each workload was interleaved `before/after/after/before` on one resident server at a time.

| Model | Mode | Workload | `0.3.5` median (tok/s) | `0.3.6` median (tok/s) | Ratio | Parity |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Qwen2.5-Coder-7B-Base (Q4_K/Q6_K, 4.68 GB) | `LMA_DISABLE_SPECULATION=1` (pure `n=1`) | `prose_novel` | 17.51 | 18.12 | 1.03× | Exact |
| Qwen2.5-Coder-7B-Base | `LMA_DISABLE_SPECULATION=1` (pure `n=1`) | `code_fresh` | 16.46 | 17.08 | 1.04× | Exact |
| Qwen2.5-Coder-7B-Base | `LMA_DISABLE_SPECULATION=1` (pure `n=1`) | `code_edit` | 17.70 | 17.48 | 0.99× | Exact |
| Qwen2.5-Coder-7B-Base | `LMA_DISABLE_SPECULATION=1` (pure `n=1`) | `code_edit_repeat` | 17.91 | 18.10 | 1.01× | Exact |
| Qwen2.5-Coder-7B-Base | Default (speculative) | `prose_novel` | 18.45 | 18.61 | 1.01× | Exact |
| Qwen2.5-Coder-7B-Base | Default (speculative) | `code_fresh` | 17.99 | 22.39 | **1.25×** | Exact |
| Qwen2.5-Coder-7B-Base | Default (speculative) | `code_edit` | 50.49 | 70.81 | **1.40×** | Exact |
| Qwen2.5-Coder-7B-Base | Default (speculative) | `code_edit_repeat` | 46.38 | 108.61 | **2.34×** | Exact |
| Zeta2.1-8B (`Q4_K_M`, 5.07 GB) | `LMA_DISABLE_SPECULATION=1` (pure `n=1`) | `prose_novel` | 14.13 | 13.99 | 0.99× | Exact |
| Zeta2.1-8B | `LMA_DISABLE_SPECULATION=1` (pure `n=1`) | `code_fresh` | 14.61 | 14.22 | 0.97× | Exact |
| Zeta2.1-8B | `LMA_DISABLE_SPECULATION=1` (pure `n=1`) | `code_edit` | 13.82 | 14.23 | 1.03× | Exact |
| Zeta2.1-8B | `LMA_DISABLE_SPECULATION=1` (pure `n=1`) | `code_edit_repeat` | 13.83 | 13.82 | 1.00× | Exact |
| Zeta2.1-8B | Default (speculative) | `prose_novel` | 13.64 | 12.98 | 0.95× | Exact |
| Zeta2.1-8B | Default (speculative) | `code_fresh` | 13.40 | 15.29 | **1.14×** | Exact |
| Zeta2.1-8B | Default (speculative) | `code_edit` | 30.59 | 63.12 | **2.06×** | Exact |
| Zeta2.1-8B | Default (speculative) | `code_edit_repeat` | 31.26 | 79.29 | **2.54×** | Exact |

### Verification
- Batched Metal parity harness (`n ∈ {1, 2, 3, 4, 5, 6, 8, 9, 12, 15, 16}` vs sequential `n=1`): **100% top-1 token match** on both Qwen2.5-Coder-7B and Zeta2.1-8B (`max_abs_diff <= 0.0636`).
- Rust release unit tests (`runtime::speculation` + `runtime::inference::tests`): **108/108 passed**.
- Ignored real native Metal regressions (`tiny_llama_fixture.py`): **2/2 passed** (`real_native_text_cache_reset_and_greedy_parity` and `real_native_cancelled_prefill_and_output_preserve_verified_checkpoint`).
- Python suites: `tests/test_benchmark_edits.py` (**11/11 passed**) and `tests/acp_stdio.py` against release `lma 0.3.6` (**passed**).
- Release binary path audit: clean (no user/workspace/external-volume paths embedded).

## 0.3.7 Apple M5 Metal 4 prefill acceleration & macOS symlink fixes

### Additional GPU optimizations
- **Vectorized bit-exact K-quant dequantization** (`kernels/dequantize.h`):
  - Replaced scalar byte-by-byte loads in `dequantize_q4_K` and `dequantize_q6_K` with `uchar4` / alignment-safe `packed_uchar4` vector loads and FP32 `fma(float4(...), dl, -ml)` (verified `0.000000` max diff vs upstream at `N=32`). Accelerates `kernel_mul_mm`, `kernel_mul_mm_small`, and MoE `kernel_mul_mm_id`.
- **Vectorized threadgroup stores in `kernel_mul_mm`** (`kernels/mul_mm.metal`):
  - Replaced 16 branched scalar stores with 4 vectorized `vec<SA, 4>` stores on the full-chunk fast path (`k_pos + 16 <= K`).
- **Metal 4 Neural Accelerator medium-batch tiles** (`kernels/mul_mm.metal`, `ggml-metal-common.*`, `ggml-metal-device.cpp`, `ggml-metal-fusion.cpp`):
  - Added `64×32, NK=64, NSG=4` (`ne11 ∈ [17, 32]`) and `64×64, NK=64, NSG=4` (`ne11 ∈ [33, 64]`) Metal 4 `mpp::tensor_ops::matmul2d` kernels with fused `MUL_MAT + ADD` residual add across `Q4_K`, `Q6_K`, `Q5_K`, `Q8_0`, and `Q4_0`, eliminating the `NRB=128` tile waste on short/medium prompts and prefill remainder chunks.

### Bug fixes
- **macOS `/var`/`/tmp`/`/etc` root symlink handling**:
  - `src/import/tensors.rs` (`open_regular`): steps through `/private` with `O_NOFOLLOW | O_DIRECTORY` for absolute macOS paths under `/var`, `/tmp`, or `/etc`, fixing `ENOTDIR` failures on HF/safetensors imports without weakening symlink race protection.
  - `src/fetch/store.rs` (`same_location`): falls back to canonicalizing the existing parent directory when a leaf artifact was removed during an interrupted install, fixing false alias-conflict errors on resume.
  - Resolved remaining macOS path canonicalization and ACP allowlist test issues in `src/fetch/store.rs`, `src/runtime/hosting.rs`, and `tests/cli.rs`, plus the dead-code warning in `src/runtime/openai_files.rs`.

### Interleaved A/B measurements (`0.3.5` vs `0.3.7`, Apple M5, `temperature=0`, `seed=42`, 2 alternating rounds)

All runs below matched SHA-256 output hashes and exact token counts (`100%` parity):

| Model | Metric | Workload | `0.3.5` median | `0.3.7` median | Speedup | Parity |
| --- | --- | --- | ---: | ---: | ---: | --- |
| Qwen2.5-Coder-7B-Base | TTFT (lower better) | `ttft_32` (26p) | 148.5 ms | 85.1 ms | **1.74×** | Exact |
| Qwen2.5-Coder-7B-Base | TTFT (lower better) | `ttft_1024` (1727p) | 2755.5 ms | 2713.0 ms | 1.02× | Exact |
| Qwen2.5-Coder-7B-Base | Decode (higher better) | `prose_novel` | 23.36 tok/s | 23.97 tok/s | 1.03× | Exact |
| Qwen2.5-Coder-7B-Base | Decode (higher better) | `code_fresh` | 23.58 tok/s | 30.10 tok/s | **1.28×** | Exact |
| Qwen2.5-Coder-7B-Base | Decode (higher better) | `code_edit` | 83.40 tok/s | 99.74 tok/s | **1.20×** | Exact |
| Qwen2.5-Coder-7B-Base | Decode (higher better) | `code_edit_repeat` | 72.12 tok/s | 164.42 tok/s | **2.28×** | Exact |
| Zeta2.1-8B (`Q4_K_M`) | TTFT (lower better) | `ttft_32` (27p) | 157.4 ms | 89.3 ms | **1.76×** | Exact |
| Zeta2.1-8B (`Q4_K_M`) | TTFT (lower better) | `ttft_64` (158p = 128+30) | 349.4 ms | 282.2 ms | **1.24×** | Exact |
| Zeta2.1-8B (`Q4_K_M`) | TTFT (lower better) | `ttft_320` (559p) | 934.0 ms | 904.1 ms | 1.03× | Exact |
| Zeta2.1-8B (`Q4_K_M`) | Decode (higher better) | `prose_novel` | 23.36 tok/s | 23.24 tok/s | 0.99× | Exact |
| Zeta2.1-8B (`Q4_K_M`) | Decode (higher better) | `code_fresh` | 23.61 tok/s | 27.72 tok/s | **1.17×** | Exact |
| Zeta2.1-8B (`Q4_K_M`) | Decode (higher better) | `code_edit` | 60.84 tok/s | 125.71 tok/s | **2.07×** | Exact |
| Zeta2.1-8B (`Q4_K_M`) | Decode (higher better) | `code_edit_repeat` | 64.98 tok/s | 155.46 tok/s | **2.39×** | Exact |

### Full validation (`0.3.7`)
- Rust release library suite (`cargo test --release --lib`): **743/743 passed** (`0 failed`).
- Rust release CLI integration suite (`cargo test --release --test cli`): **73/73 passed** (`0 failed`).
- Real native Metal regressions (`tiny_llama_fixture.py`): **2/2 passed**.
- Python suites: `tests/test_benchmark_edits.py` (**11/11 passed**) and `tests/acp_stdio.py` against release `lma 0.3.7` (**passed**).
- Release binary audit: **zero** private paths, **zero** compiler warnings in `lma`, ad-hoc signed (`Identifier=lma`).

## 0.3.8 Universal Metal 4 quant coverage, adaptive 63-token speculation, CLI/TUI polish & SSE webapp overhaul

### GPU & speculative inference upgrades
- **Universal Metal 4 Neural Accelerator quant coverage (`13` GGUF formats)**:
  - Extended `small16` (`32×16, NK=64, NSG=4`, `n ∈ [9, 16]`), `med32` (`64×32, NK=64`, `n ∈ [17, 32]`), and `med64` (`64×64, NK=64`, `n ∈ [33, 64]`) + fused `MUL_MAT + ADD` kernels across **13 GGUF quantization formats**: `Q4_K`, `Q6_K` (`med32`/`med64`; keeps specialized `RT=2` MMA for `n=9..16`), `Q5_K`, `Q3_K`, `Q2_K`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`, `IQ4_XS`, and `MXFP4`.
  - Vectorized bit-exact FP32 dequantization in `kernels/dequantize.h` for `Q4_K`, `Q6_K`, `Q5_K`, `Q4_0` (`packed_uchar4`), and `Q4_1` (`uchar4`).
- **Adaptive lossless 63-token speculative window (`src/runtime/speculation.rs`, `src/runtime/inference.rs`)**:
  - Raised `MAX_DRAFT_TOKENS` from `15` to **`63`** (aligned to the `82 ms` `n=32` and `113 ms` `n=64` Metal 4 batched matmul tiles).
  - Starts at `15.min(max_draft)` so unmatchable/novel prose pays zero extra verification cost, ramps `15 → 31 → 63` on confirmed acceptance streaks (`draft_index == draft.len()` with `draft.len() >= 12`), holds `>= 31` on `accepted >= 12`, and snaps back to `15` on `< 4` accepted or miss.
- **Lossless two-model draft speculative decoding (`-dl` / `--draft-model`, `src/runtime/inference.rs`)**:
  - Optional neural draft model (same vocab family, e.g., `lma s qwen2.5-coder:7b-base -dl qwen2.5-coder:0.5b`) with load-time tokenizer/BOS/EOS compatibility verification, persistent KV-cached `DraftSession`, adaptive draft window (`2..=12`), and two-tier selection (free n-gram cache for edits/repeats + neural draft model for fresh novel prose). Verified bit-for-bit token parity on CPU & Metal (`4` target decode calls vs `31` reference, `7.8×` fewer target calls).
- **Hardware physics boundary (pure `n=1` decode)**:
  - On Apple M5's ~128 GB/s unified memory bus, a 4.4–4.7 GiB dense `Q4_K`/`Q6_K` model has a ~27–29 tok/s theoretical single-token DRAM bandwidth ceiling (~24 tok/s under Low Power Mode). Pure unspeculated `n=1` prose remains at that hardware ceiling; gains above 1× come strictly from exact lossless batched verification and faster short/medium prompt prefill.

### Interleaved A/B measurements (`0.3.5` vs `0.3.8`, Apple M5, `temperature=0`, `seed=42`)

All runs below matched SHA-256 output hashes and exact token counts (`100%` parity):

| Model | Metric | Workload | `0.3.5` median | `0.3.8` median | Speedup vs `0.3.5` | vs `n=1` | Parity |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen2.5-Coder-7B-Base | TTFT (lower better) | `ttft_32` (26p) | 153.8 ms | 84.0 ms | **1.83×** | — | Exact |
| Qwen2.5-Coder-7B-Base | Decode (higher better) | `prose_novel` | 24.15 tok/s | 24.34 tok/s | 1.01× | 1.01× | Exact |
| Qwen2.5-Coder-7B-Base | Decode (higher better) | `code_fresh` | 24.12 tok/s | 29.58 tok/s | **1.23×** | 1.23× | Exact |
| Qwen2.5-Coder-7B-Base | Decode (higher better) | `code_edit` | 84.70 tok/s | 92.89 tok/s | **1.10×** | 3.85× | Exact |
| Qwen2.5-Coder-7B-Base | Decode (higher better) | `code_edit_repeat` | 72.03 tok/s | 272.86 tok/s | **3.79×** | **11.3×** | Exact |
| Zeta2.1-8B (`Q4_K_M`) | TTFT (lower better) | `ttft_32` (27p) | 158.4 ms | 101.4 ms (89 ms idle) | **1.56×** | — | Exact |
| Zeta2.1-8B (`Q4_K_M`) | TTFT (lower better) | `ttft_64` (158p) | 352.3 ms | 287.4 ms | **1.23×** | — | Exact |
| Zeta2.1-8B (`Q4_K_M`) | Decode (higher better) | `prose_novel` | 23.18 tok/s | 22.27 tok/s (23.5 idle) | 0.96× | 1.00× | Exact |
| Zeta2.1-8B (`Q4_K_M`) | Decode (higher better) | `code_fresh` | 23.19 tok/s | 26.28 tok/s | **1.13×** | 1.13× | Exact |
| Zeta2.1-8B (`Q4_K_M`) | Decode (higher better) | `code_edit` | 60.75 tok/s | 113.69 tok/s | **1.87×** | 4.90× | Exact |
| Zeta2.1-8B (`Q4_K_M`) | Decode (higher better) | `code_edit_repeat` | 64.28 tok/s | 239.06 tok/s (peak 275.1) | **3.72×** | **11.8×** | Exact |

### CLI, TUI & embedded browser webapp overhaul
- **CLI (`src/runtime/list.rs`)**: Expanded `NAME` column budget (`available / 2`) so installed model names no longer truncate prematurely on 80-col terminals; compacted `$HOME` paths to `~` in terminal tables (JSON & piped output unchanged).
- **TUI (`src/tui/`)**: Rounded borders, cleaner `λ lma` header, animated Braille spinner while generating, closing bottom borders on fenced code blocks, dimmed italic `<think>...</think>` blocks, model sizes in picker, `/clear` + `/exit` + `/temp` aliases, and elapsed time + `tok/s` in usage lines.
- **Embedded Browser Webapp (`src/runtime/ui/{index.html, chat.js, style.css}`)**:
  - Real SSE streaming (`stream: true`, `stream_options: { include_usage: true }`) with live smooth `requestAnimationFrame` rendering, smart auto-scroll, live `elapsed` + `tok/s` indicator, `TTFT` + `tok/s` reply stats, and partial-response preservation on mid-stream Stop (with transparent JSON fallback and desktop IPC preserved).
  - Raised default `max_tokens` from `128` to **`2048`**.
  - `Enter` sends (`Shift+Enter` newline), plus `⌘K`/`Ctrl+K` (new chat), `Esc` (stop), clipboard image paste, and drag-and-drop image attachments.
  - Multi-model browser selector (`#web-model-select`) when `/v1/models` advertises multiple models.
  - Collapsible `<think>...</think>` reasoning blocks, italic/strikethrough/hr Markdown, and zero-dependency safe-DOM syntax highlighting (strict CSP, zero `innerHTML`, zero browser storage).
  - Full visual redesign with obsidian dark mode and one-click daylight light theme toggle (`#theme-toggle`).

### Full validation (`0.3.8`)
- Rust release library suite (`cargo test --release --lib`): **743/743 passed** (`0 failed`).
- Rust release CLI integration suite (`cargo test --release --test cli`): **73/73 passed** (`0 failed`).
- Real native Metal regressions: **2/2 passed** on `tiny_llama_fixture.py` (KV cache + cancellation checkpoint), **1/1 passed** on CPU speculative parity, and **1/1 passed** (`real_native_speculative_tokens_match_reference_and_recover`, temperatures `0.0 / 0.2 / 0.8`) on real **Qwen2.5-Coder-7B (`Q4_K`/`Q6_K`) on Apple M5 Metal 4**.
- Embedded webapp test suite (`node --test tests/chat_ui.mjs`): **69/69 passed** (`0 failed`, zero unsafe DOM/persistence violations).
- Live end-to-end smoke test on Qwen2.5-Coder-7B (ephemeral port): verified `/`, `/chat.js`, `/style.css` assets, strict CSP headers, and live SSE `text/event-stream` streaming (`12` JSON chunks + usage + `[DONE]`).
- Python suites: `tests/test_benchmark_edits.py` (**11/11 passed**) and `tests/acp_stdio.py` against release `lma 0.3.8` (**passed**).
- Release binary audit: **zero** private paths, **zero** compiler warnings in `lma`, ad-hoc signed (`Identifier=lma`).
