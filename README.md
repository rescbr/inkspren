# Inkspren

`inkspren` is a native inference engine for Thinking Machines' Inkling 2 Mini, based on Eris's [`erisinky`](https://github.com/Eriskii/erisinky). It reads GGUF model files and runs on Linux (ROCm on `gfx1201`, with experimental CUDA support for kernel testing) or Apple Silicon MacOS (Metal 4).

## Quick start

On macOS, build with `cargo build --release --locked`. On Linux, build inside the ROCm Nix shell:

```sh
nix develop --command cargo build --release --locked
```

Default features enable everything available for your platform (Metal on macOS; ROCm, IQ3/IQ2/Q4 support, the Messages HTTP server with vision, and cartridges on Linux). If you only want a single backend or subset of features, pass `--no-default-features --features <list>` (for example, `--no-default-features --features metal`, `--no-default-features --features rocm-iq3`, or `--no-default-features --features cuda,serve`). The IQ3 quant ROCm path is by far the most optimized and complete at present in this runtime, due to that being the best configuration for my GPU, a Radeon 9070XT, and not having a personal Mac to iterate on the Metal runtime to build on top of their work further.

Once it builds, you can start an interactive conversation (omitting `--model` selects a checkpoint automatically based on your free VRAM):

```sh
./target/release/inkspren chat
```

`chat` remembers your conversation across turns, and `/reset` wipes the history so you can start fresh. If you only want a single answer instead of a back-and-forth session, run `inkspren run --prompt "your question"` or `inkspren run --file prompt.txt`.

By default, `inkspren` doesn't enforce a context cap: token history and the key-value (KV) cache simply grow as you use them. You can pass `--ctx N` to cap total input and generated tokens together, or `--max-tokens N` to limit how many new tokens the model generates. Keep in mind that the context length listed inside a GGUF file describes what the model was trained on, not a guarantee of accurate recall past that range (though in practice the model has successfully recalled needles with over 1M tokens of intervening context; on ROCm IQ3, `KV4 sparse` with the GPU-resident `ColdCache` keeps decode around **90–149 tok/s** even when >90% of KV pages spill to system RAM at 45K–267K tokens, while prefill throughput scales down with context length and PCIe bandwidth), and your available memory and backend indexing still set hard physical limits. If you want shorter reasoning passes, pass `--effort low`.

Every command and option is documented in [docs/cli.md](docs/cli.md). Shared settings use full flag names, and `inkspren help` lists all of them.

A few other entry points worth knowing about:

- **ROCm architecture, optimizations & implants:** See [docs/rocm-architecture.md](docs/rocm-architecture.md), [docs/rocm-optimization-notes.md](docs/rocm-optimization-notes.md), and [docs/implants.md](docs/implants.md).
- **Benchmarks & interactive report:** Open [benchmarks/report/index.html](benchmarks/report/index.html) for the self-contained RX 9070 XT benchmark report (Criterion suites, KV-tier throughput & needle recall, writing samples, and agent baselines), and see [benchmarks/README.md](benchmarks/README.md) to reproduce or extend runs.
- **CUDA smoke testing (T4 or L4):** See [docs/cuda-colab.md](docs/cuda-colab.md).
- **Policy evaluation:** Use `inkspren policy` to evaluate a designer-authored policy against JSONL game state and observations. See [examples/policies/README.md](examples/policies/README.md) for the shopkeeper and lift examples on both the CPU reference interpreter and the native GPU backend.

## Configuration

Every shared option for `run`, `chat`, `serve`, `bench`, and `check` comes from four configuration layers, ordered from highest priority to lowest:

1. **Command-line flags.**
2. **Environment variables**, named `INKSPREN__<FIELD>` in uppercase (for example, `INKSPREN__TEMP=0.7` or `INKSPREN__PARKING_RAM_MIB=1024`).
3. **A JSONC config file**, either passed explicitly via `--cfg FILE` or loaded automatically from `$XDG_CONFIG_HOME/inkspren/config.jsonc` when that file exists.
4. **Built-in defaults**, which `inkspren help` lists.

If you pass `--cfg` with a path that doesn't exist, `inkspren` exits with an error; the default XDG config file is optional. Unknown `INKSPREN__*` environment variables and unknown keys in your config file are also errors rather than being silently ignored. Higher layers replace lower layers as a whole for scalar settings and for `tool_prefix_files` (passing `--tool-prefix-file` replaces any configured `tool_prefix_files` list rather than merging). For patches, configured `patches` apply first and any `--patch` command-line repeats append in order (`off` or `none` anywhere resets the list).

Here's an example config file:

```jsonc
// ~/.config/inkspren/config.jsonc
{
  "model": "iq3",
  "max_tokens": 1024,
  "effort": "low",
  "port": 8899
}
```

A couple of subtle details about option handling:

- **Optional values stay optional.** If you omit `--max-tokens` or `--temp`, each command uses its own default (`16384` new tokens for `run`/`chat`, `4096` for `cartridge read`, `128` for `bench`, and temperature `1.0` for inference). If you explicitly pass `0`, `inkspren` respects that `0`.
- **List settings and repeatable flags.** Base lists can be set in JSONC (`"patches": [...]`, `"tool_prefix_files": [...]`) or via comma-separated environment variables (`INKSPREN__PATCHES`, `INKSPREN__TOOL_PREFIX_FILES`), and per-invocation repeats can be passed with `--patch` and `--tool-prefix-file`. Configured `patches` apply before `--patch` repeats in order; any `--tool-prefix-file` repeat replaces `tool_prefix_files` completely.
- **Backend compatibility.** If you set an option that the current backend doesn't use, `inkspren` prints a single warning to stderr explaining the fallback it chose. If an option would silently change numerical exactness on that backend, `inkspren` refuses it with an error instead.
- **Server sampling defaults.** `serve` uses your configured sampling settings as defaults for requests that omit `temperature`, `top_p`, or `top_k`, while any values in an individual HTTP request override those defaults for that request.

### Reproducible runs (recipes)

Every benchmark, parity check and profile run goes through one file, so a number can always be traced to its exact command, environment and machine state:

```bash
cargo build --release
python3 tools/run_recipe.py --list                         # every recipe and what it measures
python3 tools/run_recipe.py matrix-decode                  # recipes/matrix-decode.toml
python3 tools/run_recipe.py serve-split --repeat 3         # more timed passes
```

A recipe (`recipes/<name>.toml`, stdlib TOML) names the program, its `args`, recipe-only `env` variables, the model `assets` it needs, `warmup` (discarded) and `repeat` (timed) counts, optional `pre` / `post` shell commands, a `[client]` for `serve` recipes (`tools/serve_bench.py`: N concurrent requests, aggregate tok/s in the window where all N decode, per-request token digests), `[[variant]]` tables (each gets the whole run loop) and `parity = true` (all timed runs of a prompt must produce the same tokens). `{prompt}`, `{prompt_file}`, `{prompt_id}` and `{ctx}` are substituted in `args`.

The runner scrubs every inherited `INK*` / `INKSPREN__*` variable, forces `INK_ASSET_CACHE` (`~/ai-models/inkspren`, `--cache` to move it) and `INK_OFFLINE=1`, refuses to start while another `inkspren` is running or an asset is missing, and writes `runs/<utc-timestamp>-<name>/`: per run the argv, env delta, `stdout`, `stderr`, exit code and wall time, plus `run.json` with the git rev and dirty flag, kernel, ROCm version, per-GPU name, clocks, temperature and power before and after, and the `pcie-link-check.py --json` report. Every engine build prints `inkspren <version> git=<rev><-dirty>` as its first stderr line.

GPU clocks drop between runs and ramp back slowly, which can make a first pass slower than later ones; that is what the discarded `warmup` run absorbs. `tools/gpu-clocks-high.sh` / `tools/gpu-clocks-auto.sh` pin both cards to the high performance level and hand control back to the driver (sudo) through a recipe's `pre` / `post`. On RX 9070 XT + RX 9070 the pin is flat but slower than the driver's own `auto` level (93.8 against 108.5 tok/s single-GPU decode, `gpu-clocks-high` against `matrix-decode`), so no recipe keeps it; the `gpu-clocks-*` recipes remain for re-measuring on other cards.

Engine switches on the split (`INK_ROCM_DEVICES`), all read once per process:

- `INKSPREN_STAGGERED_DECODE=N` (2..=8): `serve` interleaves the decode steps of up to N greedy, drafter-off requests across the two shards. Opt-in and off by default. Token-identical to sequential decoding (`stagger-parity` recipe). Measured with 4 requests: 138 tok/s against 96 sequential.
- `INKSPREN_STAGGER_PRECISE_SLOT_GUARD=0`: the staggered gather's slot guard waits on the destination's whole progress (the older barrier). Default waits only on the scatter that frees its own slot.
- `INKSPREN_STAGGER_STREAM=1` (experimental, off): a round queues each member's next step as soon as its own token is back. **Not exact**: one request per run differs from sequential (`recipes/stagger-parity-s5.toml`, `stagger-parity-s5-nopatch.toml`). 179 against 138 tok/s without implants, no gain with the loop-escape implant.
- `INKSPREN_TRACE_TICKETS=wait|poll` with `INKSPREN_TRACE_STAGGER_ROUNDS=A-B`: one `[stagger-t]` line per round of the window with, on the host clock, when each token copy was queued, first seen complete (`poll`) and read. `INKSPREN_TICKET_MODE=event|memory|stream` selects how a ticket's copy is made (debug). `recipes/stagger-tickets.toml` runs it.
- `INKSPREN_KV_PRESIZE=ROWS` (default 1024, `0` off): `serve` allocates a request's KV banks for prompt + max_tokens up front when that fits. Each on-demand growth drains both GPUs and forces a recapture of that request's decode graphs, which cost about 6% of staggered throughput on a 600-token generation. Costs about 96 KiB per row per GPU.
- `INKSPREN_TRACE_STAGGER=1..3` (with `INKSPREN_TRACE_STAGGER_ROUNDS=A-B`): per-round host and GPU timeline on stderr; `recipes/stagger-trace.toml` and `stagger-trace8.toml` run it.

## Linux (ROCm)

On Linux, `run`, `chat`, and `serve` enable LoopCD-Hidden guidance by default (Inkling's built-in hidden-state guidance for looped layers). Pass `--loopcd off` if you want unguided generation. If you have multiple GPUs, set `INK_ROCM_DEVICE` to pick the device index (the default is `0`).

### Model formats and execution profiles

For 3-bit `IQ3` weights, build with `--features rocm-iq3` (included in default Linux builds). The default native backend handles everything itself and doesn't require a GGML installation; see [docs/iq3.md](docs/iq3.md) for the native IQ3 fast path, setup, and override flags. That same `rocm-iq3` build also runs the pinned Unsloth `Inkling-2-Mini-UD-IQ2_XXS.gguf` checkpoint for standard Fast/Hidden FP16-cache inference through the native backend. CUDA can compile this code path, though CUDA execution is dramatically less tested and optimized and lacking in many of the features of the ROCm path.

ROCm inference uses the `fast` execution profile for both sampled and greedy generation:

- Pass `--greedy` when you want the highest-scoring token at every step (this is usually bad, we default to temp=1.0 sampled, it's often faster).
- Pass `--profile reference` when you want to compare execution schedules against the reference path.
- `bench` always uses greedy decoding, and `check --reference` compares prompt logits against a reference dump.
- The `fast` profile uses spare VRAM for wider prompt batches. On `Q4` models, you can set `INK_Q4_INTEGER_GU=0` to compare against floating-point expert projections without changing the rest of the profile (on CUDA this covers decode as well as prefill).

### Models and speculative drafting

If you omit `--model` (or pass `--model auto`), `inkspren` checks how much free VRAM is available on launch and picks the largest registered checkpoint that fits with KV cache headroom:

- **20 GiB or more free VRAM:** `q4` (~16.3 GiB weights)
- **13 GiB or more free VRAM:** `iq3` (~10.9 GiB weights, the default on a 16 GiB GPU)
- **10 GiB or more free VRAM:** `iq2` (~7.9 GiB weights, the default on a 12 GiB GPU)
- **Under 10 GiB free (or when VRAM can't be queried):** falls back to `iq3` on IQ3-capable builds (and `q4` on Metal). It falls back to `iq3` rather than `iq2` for now because while `iq2` supports native kernels and cold expert bank staging, speculative drafting (`DFlash2`) and `KV4` (`--kv4` / auto-sparse `KV8→KV4`) are currently still gated to `iq3`. Once those are enabled for `iq2`, this fallback will switch to `iq2`.

You can always override automatic selection with `--model iq3`, `--model iq2`, or `--model q4`, or pass `--model /path/to/model.gguf` to load a local file directly without touching the network. Registered model files are verified against pinned digests and cached on first use. Set `INK_ASSET_CACHE` to change the cache directory, or `INK_OFFLINE=1` to fail on cache misses instead of downloading.

Speculative drafting lets a small draft model propose candidate tokens that the main target model verifies in batches:

- `--drafter auto` (the default) picks the DFlash2 drafter whenever your setup is compatible (falling back to DSpark if only DSpark is cached).
- `--drafter dspark` and `--drafter dflash2` require a compatible native IQ3 target model, a GPU-resident output head, and the Fast/Hidden profile. If your configuration can't run an explicitly requested drafter, `inkspren` reports why.
- Drafting applies to single-stream `run`, `chat` (including `/new` prefix checkpoints, `--local-slots`, and `--reuse-prefix-tokens`), `cartridge read`, and `serve`, not `multistream` ticks.
- Draft tokens are only proposals: the target model's sampler and any installed patches still decide every output token.
- `--drafter off` skips loading draft assets, while still allowing compatible whole-step scalar decoding.
- The drafter keeps a bounded history without capping the target model's own context length. Checkpoints in `serve`, `chat` `/new`, `--local-slots`, and `--reuse-prefix-tokens` save and restore paired drafter state alongside the target KV cache so speculative decoding stays warm across prefix reuse and slot switches. When resuming a target-only snapshot without paired drafter state—such as a mounted `IKV1` `.ikv` cartridge or a checkpoint whose draft image was omitted—**DFlash2** seeks its tagged 2048-token sliding-window ring to the resumed position and stays live (populating from the question and generated tokens while the target verifies against the full KV cache; a future `IKV2` cartridge format can store an optional trailing DFlash2 ring section for warm token-1 drafting). **DSpark** requires contiguous history for its global attention layer and falls back to target-only decoding on target-only resumes.

### KV cache compression and paging

On native ROCm IQ3 Fast/Hidden sessions (`run`, `chat`, and `serve`), `inkspren` defaults to **dense 8-bit KV (`KV8`)** from token zero—cutting KV VRAM in half while running faster than FP16 at long context—and can automatically migrate older full-attention pages to sparse 4-bit KV (`KV4`) under VRAM pressure. Other backends/profiles default to exact FP16. Depending on your memory budget and accuracy requirements, you can override this behavior:

- **Exact FP16 end-to-end (`--kv-exact`):** Forces exact FP16 storage from token zero with no KV8 quantization and no automatic sparse KV4 migration, even when paging to RAM or disk.

- **Compress values on spill (`--kv-v8-on-spill`):** Starts in FP16; when VRAM fills up and the next page would otherwise spill to RAM, the pager compresses older, sealed GPU value pages to lossy 8-bit integers (`int8`). Dense KV, keys, sliding-window attention (SWA), and recent or active pages stay in their original format. If compression doesn't free enough room safely, pages spill as usual.

  ```sh
  inkspren run --model /path/to/model.gguf --kv-v8-on-spill --file prompt.txt
  ```

- **Explicit 8-bit KV without sparse migration (`--kv8`):** Stores both keys and values as lossy 8-bit numbers from the very first token across sliding-window and full-attention layers (including spilled pages) while keeping auto-sparse KV4 migration disabled. Model weights and other buffers are unaffected. You can't combine `--kv8` with `--kv-v8-on-spill` or `--kv4`.

  ```sh
  inkspren run --model /path/to/model.gguf --kv8 --file prompt.txt
  ```

- **Automatic growing KV migration (ROCm IQ3 default):** Resident native IQ3 `run`, `chat` (including `--local-slots` and `--reuse-prefix-tokens`), and `serve` start in dense `KV8` under Fast/Hidden. Under memory pressure, older full-attention pages migrate automatically to sparse Walsh-Hadamard Transform (WHT) 4-bit KV (`KV4`) without disturbing patches or adapters; recent full-attention pages and sliding-window pages remain `KV8`, while cold pages move to RAM or a private temporary file. The Messages server won't publish migrated state as an exact checkpoint. Pass `--kv-exact` if you want guaranteed FP16 end-to-end.

- **4-bit KV from token zero (`--kv4 full` or `--kv4 sparse`):** Opt-in on native ROCm IQ3 `run`, `chat` (including `/new` checkpoints, `--local-slots`, and `--reuse-prefix-tokens`), and `serve` (where exact prefix checkpoint parking / `--tool-prefix-file` is skipped while `WHT2` KV4 is active) with the `fast` profile (exits with an error on other backends). Both modes store lossy 4-bit keys and values for full-attention layers from the first token while keeping sliding-window attention in FP16. `full` scans every page; `sparse` uses 2-bit Walsh-Hadamard summaries (`WHT2`) to select up to 24 older pages per KV head and query group while always reading recent pages, runs segmented HIP verify graphs across the 9 non-full-attention segments around the 8 pager cuts (`123.2 tok/s` pure short-context decode), and uses a GPU-resident scan-resistant `ColdCache` (up to `2,048` pages / `264 MiB`, scaling proportionally down to `64` pages on tighter VRAM) plus persistent `max_split=1` spilling wide prefill when cold pages spill to RAM or a private temporary file (`1,380 tok/s` prefill at `129.5K` forced RAM spill with `-70.2%` PCIe H2D traffic, and `90–149 tok/s` spilled decode at `92–98%` cache hit rate). You can't combine `--kv4` with `--kv8`, `--kv-v8-on-spill`, [pre-compiled KV cartridges](docs/ikv/README.md), or `fork-exact`.

  ```sh
  inkspren run --model /path/to/model.gguf --kv4 full --file prompt.txt
  inkspren run --model /path/to/model.gguf --kv4 sparse --file prompt.txt
  ```

### Local chat features

For normal follow-up questions in `chat`, just keep typing—`chat` keeps previous turns in memory without needing any reuse flags or `--greedy`.

In standard ROCm chat, `/new` starts a fresh conversation while keeping a saved checkpoint of your input prefix so the next prompt can reuse it if it starts with the same long text. Generated history isn't carried over. Up to two checkpoints share a 512 MiB host memory budget. `/reset` clears both the current conversation and all saved checkpoints. In standard Q4 chat, `/reload` also reopens the model file.

If you want to branch several different prompts off the exact same fixed prefix, start `chat` with `--reuse-prefix-tokens N` (pick a multiple of 16 and leave room for your suffix) and type `/reuse` before each new prompt. `/reset` discards that saved prefix.

If you want multiple named chats in one process, pass `--local-slots`:

- `/slot NAME` creates a new named chat or switches to an existing one.
- `/slots` lists your active slots.
- `/drop NAME` deletes a parked chat.
- Each slot tracks its own sampling state, and `/reset` clears only the active slot while resetting its random number generator from the configured seed.
- Up to four slots share a 2 GiB RAM budget. If switching slots fails because the current chat doesn't fit in the budget, you stay in your current chat.
- You can't use `--local-slots` and `--reuse-prefix-tokens` together.

### Local exact fork

Included in default Linux builds (requires `serve` + `rocm-iq3`), `fork-exact` runs two local continuations from a single shared prefix (using dense `KV8` by default, or FP16 with `--kv-exact`):

```sh
inkspren fork-exact --model iq3 --plan fork.json
```

The plan file is JSON describing the shared prefix, the GPU memory budget for KV and recurrent buffers, and the two branches:

```json
{
  "prefix": "The depot register is stamped 8762.\n\n",
  "device_mib": 512,
  "branches": [
    {"suffix": "Question: What is the stamp?\nAnswer:", "tail_rows": 128, "max_tokens": 64},
    {"suffix": "Question: Which register is stamped?\nAnswer:", "tail_rows": 128, "max_tokens": 64}
  ]
}
```

Inputs are raw UTF-8 with no chat template or automatic separator, and each branch's full prompt must tokenize to the exact same token IDs for the shared prefix. `tail_rows` covers the branch suffix plus all generated tokens for that branch. There's no configured context cap—only the native position and row-address limits apply, not the GGUF training context length. `device_mib` budgets only the shared and private KV, convolution, and tape buffers (not model weights or scratch workspaces).

`fork-exact` interleaves greedy generation for both branches on one stream, stops each branch at end-of-sequence (EOS) or its own token cap, and prints one JSON object containing both responses, selected token IDs, and EOS flags. Nothing is saved after the command exits.

### Messages API

The local Anthropic-style Messages HTTP server (including the native CPU vision projector on Linux x86-64) is included in default Linux builds (`serve` feature):

```sh
nix develop --command cargo build --release --locked
./target/release/inkspren serve --model /path/to/model.gguf
```

By default, the server listens on `127.0.0.1:8899`:

```sh
curl http://127.0.0.1:8899/v1/messages -H 'content-type: application/json' \
  -d '{"model":"inkling-2-mini","max_tokens":256,"messages":[{"role":"user","content":"What is a tide pool?"}]}'
```

#### Requests, streaming, tools, and images

- **Streaming:** Set `"stream": true` for Anthropic-style server-sent events. Thinking blocks stream live as `thinking` / `thinking_delta` content blocks ahead of visible `text` / `text_delta` and `tool_use` blocks.
- **Tool use:** Only `tool_choice: {"type":"auto"}` is supported. When the model asks for a tool, your client runs it and sends back a `tool_result` block with the matching `tool_use_id`. If the tool failed, set `"is_error": true` and put the error text in `content`—the server keeps it in the tool role and wraps it in Inkling's native tool-error marker. Omitting `is_error` or setting it to `false` treats it as a normal tool result.
- **Per-request sampling:** You can pass `temperature`, `top_k`, and `top_p` on any request. `temperature: 0` uses greedy decoding, `top_k` must be positive, and `top_p` must be between `0` and `1`. Omitting them falls back to the CLI defaults. Per-request sampling doesn't alter retained prompt state or other requests.
- **Image inputs:** Enabled by default in Linux x86-64 `serve` builds. User messages and tool results can mix text blocks with Base64 PNG or JPEG image blocks (`source.type: "base64"`, `source.media_type`, `source.data`). On the first image request, the server verifies and loads the matching `mmproj-F16.gguf` projector through the asset cache; text-only traffic never opens it. Turns that include images keep your selected native sampler and run standard target decoding instead of speculative drafting.
  - Text and JSON framing (excluding canonical Base64 image data) are limited to 8 MiB.
  - For image requests, the full JSON body plus the decoded compressed image bytes must fit within 32 MiB.
  - Before decoding, each image header is capped at 64 megapixels and 16,384 pixels per edge. The model divides images into a 40×40 pixel grid per image token; the pinned projector pads to that grid and downsamples only when needed to stay within budget, keeping the aspect ratio intact without cropping. A single request can use up to 4,096 image tokens, which count against your normal context limit.
- **Strict rejection of unsupported features:** `inkspren` supports Inkling's trained text and tool protocol, not forced logits or schema-constrained JSON, and it refuses unsupported fields with a `400` error instead of silently ignoring them. That includes `stop_sequences` (not wired into the worker yet—responses never claim a stop sequence matched), forced tool choices (`any`, `tool`, `none`), forced content or tool modes, server-side or deferred tools.

#### Prefix reuse and `cache_control`

Send the full conversation history on every request. The loopback worker reuses its longest matching checkpoint only when every saved token matches the start of the new request, including tool definitions, system instructions, and message framing. It then prefills only the new suffix and generates the reply. Reported input token usage still reflects the full prompt. Abbreviated or unrelated histories prefill from scratch (for now, though this is somewhere we want to experiment).

Checkpoints are shared across trusted local clients—don't expose this server to untrusted users. You don't need a session header, though `X-Conversation-ID`, `X-Session-ID`, `X-OpenCode-Session-Id`, `X-Claude-Code-Session-Id`, or the `X-Polytoken-Session` / `X-Polytoken-Conversation` pair can break ties between matching checkpoints. Those headers don't isolate clients from each other. Stick to one header scheme with 1–128 ASCII bytes per ID (no spaces, control characters, or commas); malformed or ambiguous IDs bypass checkpoint reuse.

You can guide checkpoint placement with `cache_control`:

- Set top-level `"cache_control": {"type": "ephemeral"}` to mark the last supported content block, or attach `cache_control` directly to a custom tool, a text block (including system and tool-result text), a `tool_use`, or a `tool_result`. Marked parallel tool results must stay in call order.
- Supported TTLs are `"5m"` (the default) and `"1h"`. Any `"1h"` markers must come before `"5m"` markers.
- You can use up to four breakpoints per request, counting the automatic top-level breakpoint unless it lands on the same block and TTL as your final explicit marker.
- A marker only narrows where the worker can save or reuse a prefix—it doesn't add model tokens or identify a session. The server saves at most one new checkpoint per completed turn, aligned to a whole prefill chunk at or before a marked boundary (a token straddling the boundary is excluded). The TTL clock starts when a checkpoint is saved or reused, though memory pressure can evict it earlier. Small or incompatible prefixes may run cold. Requests without markers keep automatic exact-prefix reuse.
- Without explicit markers, the server prefers to save a complete input turn. A scoped conversation can keep one older exact anchor alongside its latest checkpoint when both fit, so a forked request with a different ID can reuse that older anchor and prefill only from the point where it diverges.

#### Server memory, disk parking, concurrency, and tool-prefix snapshots

- **Checkpoint parking:** By default, the server keeps up to 8 checkpoints in a shared 512 MiB host RAM budget. Adjust those with `--parking-sessions` and `--parking-ram-mib` (setting `0` disables reuse). Pass `--parking-disk DIR` on a filesystem that supports `O_TMPFILE` to spill anonymous temporary checkpoints to disk under RAM pressure or after `--parking-disk-after` seconds without a completed turn (default `900`), capped by `--parking-disk-mib` (default `2048` MiB). Stopping the server discards all checkpoints. Checkpoints preserve packed 8-bit value pages when present; if restoring them fails, the server prefills again. In serial mode, `--parking-device-after` frees idle GPU KV memory after 60 seconds by default (`0` keeps it allocated). The concurrent worker releases per-request GPU state as soon as each request finishes, while keeping model weights loaded.
- **Concurrency:** By default, the server interleaves up to 3 live requests on one model (`--active-requests 1` switches back to serial execution). Peers join at prompt-chunk or decode-window boundaries; when multiple requests are active, prefill uses smaller chunks, and each decode turn advances at most one native adaptive (`W2..W8`) speculative decode window or one scalar token for one request. Requests never share history. In the Messages API, `max_tokens` is an output ceiling rather than a memory reservation; `--max-tokens` sets an optional server-side output cap, and `--ctx` limits actual context use.
- **Active request budgets:** `--active-kv-mib` caps the combined memory reservation for overlapping requests (default `2048` MiB), including each native draft context when drafting is enabled. Active requests are charged for their actual prompt and growing state rather than their output ceiling, and a single lone request is allowed to grow past the overlap budget. You can also set `--active-device-kv-mib` to cap live GPU state (otherwise it uses available VRAM). Active request histories spill independently of the completed checkpoint store. `--admitted-requests` caps active plus queued requests (default `8`), and `--output-buffer-kib` caps buffered output text per response (default `64` KiB).
- **Idle tool-prefix preparation:** On the concurrent resident native Fast IQ3 server (with dense `KV8` or `FP16` KV and without prefill-mutating implants or `.imsa` adapters), you can pass `--tool-prefix-file FILE` (up to 8 times, each file up to 256 KiB of UTF-8) to register specific file snapshots. After a successful request returns matching content, the server prepares exact tool-result checkpoints while idle. It never opens paths named inside incoming Messages requests—it only reads those registered snapshots once at startup, so restart the server if you want to change them. Reuse requires the exact same framed prompt up through a cut inside the returned content, and any remaining suffix is still prefilled from the request. Sending `Cache-Control: private` or `no-store` skips both preparation and reuse.

## Metal

On Apple Silicon, `--kv-disk` trades generation speed for lower RAM usage without changing cache precision. `--kv8` cuts KV memory in half by quantizing the cache, which can change model output. See [docs/metal.md](docs/metal.md) for the Metal kernel architecture, benchmarks, and profiling commands.

The upstream Metal release also includes sparse KV paging, multi-agent KV sharing, parallel batching, expert offloading, and two opt-in loopback WebUIs. See [docs/metal-upstream.md](docs/metal-upstream.md) for the release commands and backend map, and [docs/technical_report.html](docs/technical_report.html) for the upstream technical report.

## Documentation & Benchmarks

- **[docs/cli.md](docs/cli.md)** — Complete CLI reference, shared config keys, environment variables, and subcommands.
- **[docs/rocm-architecture.md](docs/rocm-architecture.md)** — ROCm `gfx1201` engine architecture, memory layout, HIP graphs, KV tiers, and speculative drafting.
- **[docs/rocm-optimization-notes.md](docs/rocm-optimization-notes.md)** — RDNA 4 (`gfx1201`) kernel optimization notes, wave-by-wave engineering log, and hardware lessons.
- **[docs/implants.md](docs/implants.md)** — Native inference-time implants (`loop-escape`, `loopcd`, semantic probes / WSP, latent-write patches, `.imsa` adapters).
- **[docs/iq3.md](docs/iq3.md)** — Native IQ3/IQ2 quantization fast path, setup, and override flags.
- **[docs/ikv/README.md](docs/ikv/README.md)** — Pre-compiled `.ikv` KV cartridges.
- **[docs/multistream.md](docs/multistream.md)** — Multi-stream concurrent inference design.
- **[docs/metal.md](docs/metal.md)** & **[docs/metal-upstream.md](docs/metal-upstream.md)** — Apple Silicon Metal 4 backend documentation and upstream technical report ([docs/technical_report.html](docs/technical_report.html)).
- **[docs/cuda-colab.md](docs/cuda-colab.md)** — Experimental CUDA kernel smoke testing on T4/L4.
- **[benchmarks/report/index.html](benchmarks/report/index.html)** — Self-contained interactive HTML benchmark report (RX 9070 XT Criterion suites, KV-tier decode/prefill/needle recall, freeform writing samples, and agentic benchmark baselines).
- **[benchmarks/README.md](benchmarks/README.md)** — Benchmark suite runner, Criterion harnesses, containerized `polytoken` eval setup, and report builder.

## License

Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — Copyright (C) 2026 Eris. See [LICENSE](LICENSE) for the full text.

This license covers the engine source code only; Inkling 2 Mini model weights are not included in this repository and remain under their own terms.
