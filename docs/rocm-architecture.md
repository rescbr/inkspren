# Inkspren ROCm Runtime Architecture

`inkspren` is a native inference engine for Thinking Machines' Inkling 2 Mini. The Linux ROCm backend targets AMD RDNA 4 (`gfx1201`, developed and tuned on a single 16 GiB Radeon RX 9070 XT) and runs directly on GGUF checkpoints without GGML, llama.cpp, or any external inference runtime in the loop.[^metal]

## Model Geometry: What the Runtime Actually Executes

Inkling 2 Mini is not a plain decoder-only transformer. Its forward pass combines looped middle layers, depth-attention residual mixing, gated depthwise convolutions, and fine-grained 128-expert mixture-of-experts (MoE) feed-forward blocks. Understanding the runtime requires keeping those structural features in view, because almost every buffer layout, fusion boundary, and rollback journal exists to serve one of them.

| Parameter | Value | Runtime consequence |
| :--- | ---: | :--- |
| Physical layers (`N_PHYS`) | 24 | Weight storage holds 24 distinct layer banks. |
| Loop window (`LOOP_START..LOOP_END`) | `6..18` (12 layers) | Executed `N_PASS = 3` times per token. |
| Logical execution slots (`N_SLOT`) | 48 | `6` prelude + `3 × 12` loop + `6` coda; each slot owns distinct KV and convolution state. |
| Embedding width (`E`) | 2,304 | Divisible by 64, 192, and 256; aligns to 128-bit `float4` vectors and 32-element quant blocks. |
| Attention heads (`NH` / `NKV` × `HD`) | 24 query / 8 KV × 128 | 3:1 grouped-query attention (GQA). |
| Sliding-window extent (`EXT`) | 1,024 tokens | SWA slots use fixed 1,024-row ring buffers; full-attention slots grow with context. |
| Routed MoE (`NEXP`, `TOPK`, `FF`) | 128 experts, top-8, `FF = 1152` | Per token, 8 experts run gated SiLU-tanh (`situ`) up/gate and down projections. |
| Vocabulary (`n_vocab` / padded) | 200,058 / 201,024 | `Q5_K` output head is ~318 MiB resident in VRAM; embeddings stay host-mapped in RAM. |

Three architectural details shape the kernel schedule more than anything else:

1. **Block attention residuals (`k_mix`):** Instead of a simple `x += sublayer(x)` residual stream, Inkling maintains a pool of up to six block-start residual vectors. Before attention or MoE, a depth-attention step normalizes each stored residual, scores it against learned query vectors, and produces up to four weighted combinations (`nQ <= 4`) plus optional RMS-normalized copies for the loop controllers.
2. **Rank-64 loop controllers:** On loop passes (`LOOP_START..LOOP_END`), low-rank projections (`2E -> 64 -> 2E` for gain `dg` and forget `df`) modulate how the current state blends with the previous pass's message via `u - tanh(df) * u + tanh(dg) * m`, followed by RMSNorm. At load time, `inkspren` quantizes these controller weights and the MoE router to `Q8_0`, saving 33.2 MiB of VRAM and letting prefill run them through integer WMMA.
3. **4-tap depthwise FIR convolutions (`CS`):** Both attention outputs (plus K/V on convolution-bearing layers) and MoE outputs pass through per-channel 4-tap finite impulse response convolutions (`w0*h0 + w1*h1 + w2*h2 + w3*y`). Each slot keeps a 3-token rolling history buffer in `CS` (`NCH = 2*NKV*HD + 2*E` channels per slot). Those tiny 3-float histories create a strict chronological dependency across tokens—which is why speculative rollback needs a dedicated convolution journal rather than simply truncating a KV index.

On top of that, Inkling's generation defaults to **LoopCD-Hidden**, a built-in hidden-state guidance mechanism across the three loop passes (`alpha = 0.30`). LoopCD-Hidden reuses the pass-0 / pass-2 hidden state difference to steer the final pass without running a second model, which requires carrying an extra `2 * E` reference slice per active row in the activation arena.

## Workspace Layout and Memory Architecture

The repository is split into six Cargo crates:

- **`inkspren-core`**: GGUF parsing, pinned asset resolution and verification, tokenizer, chat/tool framing, context-growth math, the `IKV1` pre-compiled cartridge format, and backend-neutral implant specifications (`PatchPlan`, manifests, compatibility checks, cache-key hashing).
- **`inkspren-gpu`**: The ROCm (and experimental CUDA) execution engine, HIP kernel compilation (`build.rs`), device memory management, KV cache & WHT2 pager, prefill/decode/verify schedules, native DFlash2/DSpark C++/HIP draft bridge, GPU implant execution, and the concurrent `serve` worker.
- **`inkspren-serve`**: Loopback Anthropic-style Messages HTTP server (`axum` + `tokio`), request admission, SSE streaming, prefix-cache coordination, and strict validation.
- **`inkspren-vision`**: Native CPU image preprocessor and `mmproj-F16.gguf` vision projector for image inputs on Linux x86-64.
- **`inkspren-metal`**: Apple Silicon Metal 4 backend and WebUI.
- **`inkspren`** (root binary): Unified typed CLI (`figue` + `facet`) with four-layer configuration (CLI flags > `INKSPREN__*` env vars > JSONC config file > built-in defaults) and structured `facet-error` / `jane-eyre` diagnostics.

### Weight Residency and Quantization

The canonical 16 GiB checkpoint is Unsloth's mixed-quant `Inkling-2-Mini-UD-IQ3_XXS.gguf` (11.66 GB on disk, 10.9 GiB packed on GPU). Rather than dequantizing weights to FP16 in VRAM, every ROCm kernel decodes the native GGUF block formats on the fly:

- **Dense projections:** `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, and `BF16`.
- **Routed MoE gate/up stacks:** `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`, `IQ2_XS`, and `IQ1_S`.
- **Routed MoE down stacks:** `NVFP4`, `IQ4_NL`, and `Q2_0`.
- **Input embeddings (`token_embd.weight`, `Q4_K`):** Kept host-mapped in system RAM rather than VRAM; each decode or verify step uploads only the active token rows (`1,296` bytes per token).
- **Output head (`output.weight`, `Q5_K`):** Kept resident in VRAM (~318 MiB) so both the target model and DFlash2 can project directly against the same bytes with zero repacking.

When free VRAM is too tight to hold all 24 physical layer banks alongside KV headroom, `expert_spill::Placement` plans a cold-bank layout at startup. Dense projections, the output head, and hot loop layers stay resident on the GPU; remaining cold expert banks stream on demand through one bounded staging buffer.

### Activation Arena

All per-token intermediate tensors live inside one contiguous `Arena` allocation in VRAM (`crates/inkspren-gpu/src/model/arena.rs`). Every sub-buffer (`q`, `gate`, `k`, `v`, `attn_g`, `inp`, `msg`, `cat`, `act`, `part`, `fout`, `loopcd_reference`) is rounded up to a 64-float (256-byte) boundary, so every vector offset and row stride is automatically aligned for 128-bit `float4` loads and stores. During multi-token speculative verification (`WIDTH = 8`), chronological rows are stored in reverse physical order (`physical = width - 1 - chronological_row`) so that row 0's normal output tail stays contiguous with the scalar decode layout, and the extra `Q5_K` verify logits borrow unused space between row 7 and the normal logits tail at zero extra VRAM cost.

## KV Cache Tiers, Paging, and Cartridges

On native ROCm `IQ3` sessions (`run`, `chat`, `serve`), KV storage uses two tiers to keep typical contexts dense and fast while avoiding out-of-memory failures at long context:

1. **Dense `KV8` (default from token zero):** Both keys and values across all SWA and full-attention slots are stored as 8-bit quantized vectors (`int8` + compact IEEE-754 exponent scale code). This halves KV VRAM compared to FP16 and lets prefill run INT8 WMMA `S = K * Q^T`, which is faster than FP16 at long context (`3,507 tok/s` at 40K tokens, `+244 tok/s` over FP16 at half the VRAM).
2. **Automatic migration to sparse `WHT2` 4-bit `KV4` + GPU `ColdCache`:** When dense `KV8` growth hits VRAM pressure, `inkspren` automatically migrates older sealed full-attention pages into a paged 4-bit Walsh-Hadamard Transform (`KV4`) pool while keeping sliding-window slots and recent full-attention pages in `KV8`. Each 128-token page carries a 2-bit Walsh-Hadamard summary (`WHT2`); during attention, hoisted WHT2 HIP kernels score summaries and fetch at most 24 older pages per KV head and query group, spilling cold pages to host RAM and then to a private temporary file if needed. Spilled cold pages are cached in a GPU-resident scan-resistant **`ColdCache`** (`cache/pager/wht/cold.rs`, proportional `2048 → 64` page tiers up to `264 MiB`, frequency cap 4 with periodic aging and MRU probation, double-buffered dynamic page tables, and coalesced contiguous-slot H2D DMAs), sustaining **90–149 tok/s** spilled decode at **92–98% hit rate** across `45K–267K` tokens. Short-context `--kv4 sparse` decode captures 9 segmented HIP verify graphs around the 8 full-attention pager cuts (`123.2 tok/s` pure decode), and spilling wide prefill stays active across capture with `max_split=1` KV4 arenas (`-26%` arena VRAM; `1,380 tok/s` at `129.5K` forced RAM spill with `-70.2%` PCIe H2D).
3. **Explicit overrides:** `--kv-exact` guarantees FP16 end-to-end. Dense `KV8` supports `serve` prefix checkpoints, idle `--tool-prefix-file` preparation, `fork-exact`, `chat` `/new`, `--local-slots`, and `--reuse-prefix-tokens`; state that auto-migrated into sparse `KV4` skips exact checkpoint publication. `--kv4 full` or `--kv4 sparse` starts in 4-bit KV from token zero. `--kv-v8-on-spill` starts in FP16 and compresses sealed GPU value pages to `int8` only when VRAM fills up.
4. **Pre-compiled `IKV1` cartridges (`docs/ikv/README.md`):** Long static documents can be prefilled once and saved as a portable `.ikv` cartridge on disk, then mounted directly into future sessions without re-running prefill.

## Execution Schedules: Prefill, Scalar Decode, and Speculative Verification

`inkspren` chooses between three distinct GPU execution paths depending on batch size and active features.

### 1. Prefill (`B256` Fast Schedule and 3-Pass Wavefront)

Prompt tokens are processed in chunks (up to `B = 256` tokens per chunk in `--profile fast`, or narrower when VRAM is constrained):

- **Dense projections:** Large `Q5_K` and `Q6_K` projections run packed FP16 Wave Matrix Multiply-Accumulate kernels (`qk_wmma.hip`, 4-tile 64 tokens/CTA with 8 KiB LDS staging). `Q8_0` projections (including loop controllers and routers) pre-quantize activations via `k_quant_x_q8` and run 64-token INT8 WMMA (`q8_wmma.hip`, 9.2 KiB LDS union).
- **Routed MoE:** A device-side counting sort (`k_wmma_group_pair`) partitions the `B × 8` token-expert assignments by expert ID into two queues without host readback:
  - *Busy experts* (`count >= 8`) run 4-tile / 2-tile / 1-tile integer WMMA (`k_wmma_q8_gu_*_pair` and `k_routed_down_mmq_*_pair`), cooperatively staging the IQ2/IQ3/IQ1 dequantization codebooks into LDS once per workgroup before the persistent tile loop.
  - *Sparse experts* (`count < 8`) run grouped vector kernels (`k_grouped_gu_*_bounded`, `k_grouped_down_*_bounded`).
- **Attention:** `tensor_attention.hip` runs a GQA-packed `BM=128 × BN=32` Wave32 WMMA FlashAttention kernel. Under `KV8`, the `S = K * Q^T` matmul uses INT8 WMMA directly on 4 KiB raw `int8` LDS tiles, and full-attention interior tiles (strictly below the causal diagonal and outside the relative-bias window) execute a branchless fast path with zero mask, rel-bias, or `isfinite` branches.
- **3-Pass Wavefront Prefill (`schedule/wavefront.rs`):** When memory pressure forces sequential prefill chunks below 2,048 tokens (or when `INK_WAVEFRONT=1` is set), the scheduler can fuse the three loop passes across a sliding ring of token chunks (`k_ring_xfer`) while preserving LoopCD-Hidden and draft-tap parity.

#### Pipelined prefill on the split

With the pipeline split and no drafter, a wide Fast prompt of at least `2 x 2048` new rows is cut into sub-chunks of `wide rows / 2`, each on its own arena rows of both shard replicas (`schedule/pipe.rs`, `Engine::pipelined_prefill`). Sub-chunk `k` runs `A0(k), B0(k)` (shard 0's slots 0..11, then shard 1's 12..23), and the next round `A1(k), B1(k), A2(k), B2(k)` and its head rows, followed by the newer sub-chunk's `A0(k+1), B0(k+1)`, whose rows `k` has just left. Shard 1 therefore runs `B0(k), B1(k), B2(k), B0(k+1), ...` while shard 0's embedding stage and prelude of `k + 1` cover `B2(k)`; `A1` and `A2` depend on `B0` and `B1` of the same sub-chunk and stay serial. Every visit reads only its own slot's history for earlier positions (KV, conv state, SWA ring) on its own shard's stream; loop messages, the residual pool and the LoopCD reference live in the sub-chunk's arena rows. Two staging slots per direction keep the crossings in flight, and the embedding upload rings through two pinned buffers. Both streams drain before decode. `INKSPREN_PIPELINED_PREFILL=0` restores the sequential schedule, which also serves one-sub-chunk prompts, the drafter (its tap lease is consumed from row zero after each chunk), reference profile, pager and multistream. `INKSPREN_TRACE_PIPELINE=1` prints per-sub-chunk segment times, crossing waits and busy/idle per shard. Measured (IQ3, drafter off): 12K and 33.6K prompts run 9-13% faster than the sequential split, still below the single GPU.

### 2. Whole-Step Scalar Decode (`whole_B1`)

When speculative drafting is disabled (`--drafter off`) or bypassed (for example, on an image turn or armed policy readout), eligible dense decode steps capture the entire 48-slot forward pass into one reusable HIP graph (`WholeDecode`). Before each launch, the host uploads a tiny 32-byte `step_meta` struct and the current token's embedding row; the GPU executes the full forward pass in one `hipGraphLaunch` with zero per-kernel host dispatch overhead.

With the pipeline split (`INK_ROCM_DEVICES=a,b`, layers 0–11 on shard 0, 12–23 on shard 1), the same step is captured as six segment graphs, three per shard, each on its own shard's stream; a second `step_meta` copy is uploaded on shard 1 for its attention kernels. Per step the host launches segment, crossing, segment, and so on: a gather of the stale arena vectors into a fixed exportable staging buffer on the source shard, one cross-device event record and wait, then the destination segment graph, whose first node scatters the staged rows into its own arena replica. Verify trials `W2..W8` capture the same way, with the undo journal, conv journal and verifier buffers held per shard. `INKSPREN_SPLIT_GRAPHS=0` keeps the split on eager launches; `INKSPREN_TRACE_GRAPHS`, `INKSPREN_TRACE_CROSSING`, `INKSPREN_TRACE_SEGMENTS` and `INKSPREN_TRACE_DRAFT` print capture, crossing, per-segment timing and draft-window diagnostics.

### 3. Speculative Decoding (`DFlash2` + Adaptive `W2..W8` Verify Graphs)

Speculative decoding provides most of `inkspren`'s decode throughput. The target model and the drafter share one HIP stream and never copy logits or hidden states back to the CPU between drafting and verification:

```mermaid
flowchart TD
    T["Target forward pass (accepted prefix)"] -->|"writes 4 tapped bf16 hidden layers"| C["DFlash2 commit graph (O(1) SWA-2048 tagged ring)"]
    C --> D["DFlash2 draft graph (1 static graph, 549 MiB VRAM, shared Q5_K head)"]
    D --> P["k_verify_pack (1 thread)"]
    P -->|"1-shot 60 B D2H receipt (valid prefix + conf[0..7])"| A["AdaptiveSpecWidth::choose_with_conf() -> W in 2..=8"]
    A --> U["Undo::save (k_copy_2d_u16 + CS/toks dtod)"]
    U --> V["Launch cached W-row HIP verify graph"]
    V -->|"Greedy"| G["k_verify_collect (1-shot D2H argmax + implant cutoff gate)"]
    V -->|"Sampled"| S["2-stage GPU top-candidate extractor (2 KiB D2H/row)"]
    G --> W["Walk accepted prefix (keep in 1..=W)"]
    S --> W
    W --> R["Undo::restore(keep) + k_commit_conv_prefix"]
    R --> T
```

Key pieces of this pipeline:

- **Zero-repack `DFlash2` (`draft/native/vendor/nib/`):** A 5-layer bidirectional sliding-window (`SWA = 2048`) drafter that proposes 7 candidate tokens in parallel from 4 tapped target hidden states plus a candidate-path selector (`rank = 256`, `top_k = 16`). Rather than duplicating and repacking the target's `tok_embd` and `lm_head` to `Q8_0` (which originally cost 934 MiB of VRAM), `bridge.hip` uploads only the single anchor embedding row (`1,296` bytes) per draft and runs a 7-row `Q5_K` `fdot2` kernel (`df2_q5k_lm_head_m7_kernel`) directly over the target's resident `output.weight`. Total drafter footprint is 549.3 MiB, running in a single static HIP graph. Because its KV ring is position-tagged, DFlash2 can `seek_empty(pos)` on target-only resumes (such as mounted `IKV1` cartridges) and stay active while `DSpark` (which has a global attention layer) falls back to target-only decode.
- **Lazy-captured `W2..W8` verify graphs (`schedule/verify_graph.rs`):** `VerifyBuffers` maintains 7 independent graph slots (`graphs[width - 2]`). Each width captures a whole-step HIP graph on first use (~3.5–4.3 ms build time, ~920 nodes) and replays it with zero capture overhead thereafter. At the start of `Session::generate`, dense KV and token-tape capacity are pre-reserved once for the decode turn (capped at `+512 + WIDTH` rows) so mid-turn 64-token KV resizes do not repeatedly wipe and recapture the cached graphs.
- **Exact rollback without full KV copies:** Before launching a `W`-row trial, `Undo::save` copies only the `W` physical KV rows that the trial will overwrite (`k_copy_2d_u16`, one launch per KV bank), plus `CS` and the `W + 1` token-tape entries. During the trial, fused attention and MoE post-conv kernels record the intermediate convolution states for rows `0..W-3` into a 5-slot `VerifierPrefix` journal (`row0`). If the walk accepts `keep < W` tokens, `Undo::restore` rewinds `CS` to exact state `keep` via `k_commit_conv_prefix` and restores only the rejected `keep..W` KV rows.
- **Cost-aware + confidence-gated width (`draft/spec_width.rs`):** `AdaptiveSpecWidth` tracks a rolling per-width measured step-cost table (`CostTable`, excluding graph-build spikes, separated by context-length bucket and dense vs. paged mode) alongside per-depth online acceptance statistics. `k_verify_pack` piggybacks DFlash2's 7 confidence scores onto the existing 1-shot receipt readback (60 bytes instead of 32 bytes; zero extra syncs or VRAM). For every window, the controller calibrates each depth's confidence online (`alpha_d = (accepted_d + prior) / (conf_sum_d + prior)`) and picks the width `W` maximizing `E[keep(W) | conf] / cost(W)`—shrinking uncertain windows to `W2`/`W3` and widening confident runs to `W5`+ (toggleable via `INK_CONF_GATE=0`, or pinned via `INK_SPEC_WIDTH=N`).
- **Exact GPU sampling (`state.hip`):** Non-greedy decoding avoids transferring 800 KiB of FP32 logits per row to the host. `k_sample_cands_stage1` and `k_sample_cands_stage2` compute the softcapped global max, exact full-vocab partition sum `Z`, NaN flag, and all candidate logits within `12 * temp` of the max into a 2 KiB buffer (`516 u32` words), producing bit-exact sampling with ~400× less PCIe traffic.

## Model Implants and Speculative Transaction Safety

Inspired in part by [Weight-Space Micromachines](https://dimitrisp.substack.com/p/weight-space-micromachines-brain) (small targeted circuits, sensors, and steering interventions attached directly to an existing model's forward pass), runtime model interventions compile into a single backend-neutral `PatchPlan` (`crates/inkspren-core/src/implant/`) applied over unmodified GGUF weights, with a deterministic `cache_key` hash so prefix checkpoints from incompatible patch plans are not reused across configurations. For the experimental progression behind `loop-escape`, compiled policies, and the earlier steering dead ends, see [docs/implants.md](implants.md).

### Hook Sites and the Zero-Sync Signal Bus

The forward pass exposes nine `HookSite` points (`Embed`, `PreVisit`, `PostAttnProj`, `PreAttnOutProj`, `PostAttnOutProj`, `PostMoeExperts`, `PostVisit`, `PreOutputHead`, `Unembed`), guarded by a 16-bit `HookMask` so unhooked sites have zero runtime cost.

```mermaid
flowchart LR
    E["Embed"] --> PV["PreVisit"]
    PV --> A["Attention + Combine"]
    A --> PREWO["PreAttnOutProj (gated head damping)"]
    PREWO --> WO["wo + 4-tap conv"]
    WO --> M["Routed MoE (top-8)"]
    M --> PMOE["PostMoeExperts (sparse sensors / writers)"]
    PMOE --> CONV["MoE 4-tap conv + PostVisit"]
    CONV -->|"slots 0..47"| PV
    CONV -->|"after slot 47"| PH["PreOutputHead (policy circuit)"]
    PH --> U["Unembed"]
    PMOE -.->|"device f32/u32 write"| BUS["SignalBus (64 slots, VRAM)"]
    BUS -.->|"zero-sync threshold gate"| PREWO
```

Currently the runtime supports the following, with some more flexible options to come:

1. **`loopcd` (`LoopCD-Hidden`):** Built-in looped-layer hidden-state guidance (`alpha`, `passes`).
2. **`loop-escape` / WSP sparse sensors, writers, and attention actuators:** Enabled by default for generation (`loop-escape` suppresses runaway repetition loops without retraining). Sparse MoE sensors (`GpuSparseSensor`) watch selected routed experts/channels on specific physical layers and write exponentially decayed activations into a 64-slot device-side `SignalBus` (`values: f32[64]`, `sensor_triggers: u32[64]`, `actuator_fires: u32[64]`). A paired host-side exact-token-cycle fallback (`CycleEscape`, 512-token per-sequence ring covering periods `1..=128`, zero GPU syncs while dormant) pulses the same `SignalBus` slot when a verbatim cycle falls below the neural sensor threshold. Attention actuators (`GpuAttnActuator`) damp configured attention heads at `PreAttnOutProj`, optionally gated by a signal threshold (`signal > gt`), with zero host synchronization. Sparse MoE writers (`GpuSparseWriter`) inject calibrated directional vectors (`axis_u` / orthogonalized `orth_v`) when triggered.
3. **Persona LoRA blends (`persona` / `.ilora`):** Low-rank adapter deltas fused or applied at layer projection sites.
4. **Compiled policy state machines (`policy`):** Designer-authored rules compiled into deterministic pre-unembed steering and readout circuits (`inkspren policy`, `policy_head.rs`).
5. **Multistream adapters (`.imsa`):** Multi-channel concurrent stream adapters with dedicated non-ring KV indexing and channel embeddings (`docs/multistream.md`).

### Keeping Speculative Verification Exact Under Stateful Implants

Stateful sensors and gated actuators create a hazard for multi-token speculative verification: if row 1 of a 4-token verify trial triggers a sensor that flips a gated actuator on row 2, then row 2's pre-computed logits inside the batched verify graph did not observe that actuator firing—and if row 1 is rejected by the sampler, any live `SignalBus` or `WriterDiag` mutations from rows `1..3` must not leak into future steps.

The runtime handles this inside the captured verify graph with two staging mechanisms (`implant/speculation.rs` and `implant/writer_trial.rs`):

- **Signal-bus trial fold and cutoff gate:** During a verify trial, sensors stage per-row excitations instead of mutating live `SignalBus` state. At the end of the trial, a compiled device program folds rows `0..W` chronologically, evaluates every gated actuator condition, and writes the first row where a dynamic gate flips into `receipt[DETECTOR]` (`safe_rows`). The host reads `safe_rows` in the same D2H transfer as the argmax receipt (`verify_collect`), accepts at most `safe_rows` rows from the trial, publishes only `keep` rows onto the live `SignalBus`, and drops to one scalar step (`Detector::Scalar`) if the walk actually crosses the gated boundary.
- **Slot-keyed `WriterTrial` sidecar:** `SparseMoeWriter` stages per-row amplitudes indexed by `(slot, writer, row)` into a fixed `STAGE_WIDTH = 8` buffer, folds them into per-row snapshot planes (`k_implant_writer_fold_trial`), and publishes only row `keep - 1` onto the live `WriterDiag` accumulators (`k_implant_writer_publish_trial`) after commit. Because staging is purely slot-keyed with no per-trial counters, the entire implant transaction replays identically inside captured HIP graphs.

## Messages HTTP Server (`serve`) and Vision

`inkspren serve` wraps the ROCm engine in a single-GPU multi-sequence worker (`crates/inkspren-gpu/src/serve/`) behind an `axum` loopback server (`127.0.0.1:8899`) exposing `GET /v1/models` and `POST /v1/messages` (with SSE streaming including live `thinking` / `thinking_delta` blocks ahead of `text` / `tool_use`, Anthropic-style tool-use framing, per-request sampling overrides, and `cache_control` prefix checkpoints):

- **Shared weight owner, isolated per-sequence state:** Model weights and the DFlash2 drafter weights are loaded once (`weight_owners = 1`, `drafter-owner = 1`). Each admitted request receives a forked DFlash2 context (`ink_draft_fork_context`), its own `VerifyBuffers` / `Undo` journal, `SignalState` (if implants are active), and budgeted KV allocation.
- **Longest-prefix checkpoint reuse:** Completed turns can park paired target KV + drafter checkpoints in RAM (and optionally disk) under explicit `parking_*` budgets. Incoming requests match the longest exact token prefix (including system prompt and tool declarations), restore both target KV and drafter state, and prefill only the new suffix.
- **Lazy CPU vision projector (`inkspren-vision`):** Base64 PNG/JPEG image blocks are decoded, aspect-preservingly resized onto the model's `40 × 40` patch grid (up to 4,096 image tokens), and projected through `mmproj-F16.gguf` loaded lazily on the first image request. Image-bearing turns bypass speculative drafting while keeping the configured sampler.

### `serve` on the Pipeline Split (`INK_ROCM_DEVICES=0,1`)

The concurrent worker swaps every request's sequence state on **both** shards (`SequenceBuffers::replica` in `device/mod.rs`: KV banks, `cs`, `toks`, tap lease and the verifier table; `Engine::new_sequence` / `swap_sequence` in `lib.rs`). A request therefore costs its KV twice, once per GPU, and both replicas grow together through `Geometry::resize_replica`; a growth on either shard retires that request's segment graphs. Checkpoints fold shard 1's visits into the image (`PrefixState::merge_replica`) and restore the same image onto both shards, so prefix reuse and `--parking-disk` work unchanged. A solo request decodes from the stitched whole-step segment graphs: the wide prefill arena is released as soon as the prompt ends, because per-slot graphs cross eagerly and are slower on a split.

Enabled with the split: concurrent requests, SSE streaming, sampled and greedy decoding, DFlash2 with per-request drafter state, prefix checkpoints (RAM and disk), cancellation, tool calls, `--tool-prefix-file` (untested end to end), vision turns (untested: `mmproj` is not downloaded; image rows go to shard 0's embedding stage and ride the first crossing). Still refused with a clear error: `--kv4` / sparse pager / KV spill (no split path), `--cartridge-dir` (a splice uploads rows into shard 0's banks only), `fork-exact`, `--local-slots` and `--reuse-prefix-tokens` (`chat` slot snapshots need the same two-shard capture/restore as checkpoints, not wired).

`INKSPREN_STAGGERED_DECODE=N` (N in 2..=4, off by default) interleaves the scalar (drafter-off) whole-step graphs of N decoding requests segment by segment on the two shard streams, one embedding tile row and crossing staging slot per step in flight (`serve/concurrent.rs::Scheduler::stagger_round`, `Engine::stagger_replay`). **Experimental: a second step in flight currently memory-faults in `k_whole_attn` (reproduced with and without interleaving, only when the two steps use different embedding tile rows); do not enable outside a debugger.**

[^metal]: The workspace also carries a Metal 4 backend (`crates/inkspren-metal`) inherited from Eris's upstream [`erisinky`](https://github.com/Eriskii/erisinky) and a CUDA compilation path for kernel smoke-testing. The ROCm `IQ3` path is the primary focus of this document because it holds the full optimization, paging, speculation, and implant stack.
