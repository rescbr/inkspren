# Native multistream

> [!NOTE]
> Multi-stream mode needs a trained LoRA adapter or fine-tune to do anything genuinely useful. Without one (`--base`), the output channels just run the untrained base weights and tend to produce identical or incoherent text. Eris may have trained an adapter for this architecture, but we don't have it and haven't trained one of our own yet.

`inkspren multistream` runs Inkling's multi-channel tick-based inference loop directly on Linux ROCm:

```sh
inkspren multistream --model PATH.gguf --base --tick-script events.jsonl --max-ticks 128
inkspren multistream --model PATH.gguf --adapter PATH.imsa
```

## Driving ticks and reading output

Each JSON line in a tick script advances the model by one tick. By default, there are three input slots—user, peer, and tool result—and each slot takes a token ID, a text string, or `null`. Text strings queue up on their channel and drain one token per tick, so include framing and end-of-message tokens explicitly when your adapter expects them.

- Passing `{"inputs":[null,null,null]}` advances the model with no external input.
- Adding `"interrupt":true` clears any queued input tokens before accepting the new tick, without erasing model state or rewriting previous output.
- If you run `multistream` interactively without `--tick-script`, the terminal accepts bare text, JSON lines, and the commands `/idle`, `/interrupt`, `/reset`, `/config`, and `/quit`.

```jsonl
{"inputs":["hello",null,null]}
{"inputs":[null,"peer text",null]}
{"inputs":[null,null,null],"interrupt":true}
```

Standard output is JSONL. Each line reports the actual input token IDs, the active rows with their convolution positions and shared key indices, and the sampled token IDs and decoded text deltas for `thinking`, `user_output`, `agent_msg_output`, and `tool_calls`. Note that `tool_calls` is just an inert output record here—in CLI/JSONL mode, `multistream` doesn't automate peers or execute tools. (If you want the browser interface instead, pass `--webui` or `--port` to start the loopback HTTP+SSE WebUI on `127.0.0.1`.)

## Execution semantics

Each tick runs one recurrent traversal using native `fast` quantized projections, native experts, and LoopCD-Hidden guidance:

- All output channels advance on every tick, even when they emit silence; silent or missing input channels don't advance.
- The shared FP16 KV cache stores only non-silent rows. At each layer visit, a row attends to earlier eligible keys plus its own fresh FP32 K/V, never to a sibling channel's new values from the same tick. That means a concurrent tool result first becomes visible to other channels on the next tick.
- Sliding-window attention measures distance in ticks rather than intervening tokens.
- `--max-kv` caps total non-silent keys in the shared cache; multistream mode doesn't spill KV pages to RAM or disk.
- With `INK_ROCM_DEVICES=0,1` the tick, chunk-mode dump and dump-daemon paths run the same layer-12 pipeline split as `run` (shard 0: embedding and layers 0–11; shard 1: layers 12–23 and the output heads). The FP16 KV, conv state and token tape replicate on both GPUs, dumps read from the shard that owns the cut, and `--device` is refused.

Passing `--base` runs without learned adapter weights. Every output channel starts with silence feedback and shares the same untrained base embedding and output head, so identical or incoherent outputs are normal. Passing a valid `IMSA0001` sidecar via `--adapter` enables channel embeddings, per-pass LoRA adapters, structural weights, special-token deltas, and optional output heads. No trained sidecar is bundled in this repository; match any sidecar to its base GGUF and tokenizer. Native framing warms up the adapter preamble at startup and replays it on `/reset`. Because native `fast` and `hidden` kernels use different rounding and reduction orders from upstream Metal, this mode matches the upstream tick and adapter semantics rather than guaranteeing bitwise identity with Metal.

## Custom channel layouts

Older `IMSA0001` archives without a `channels` field default to the original three-input, four-output layout. Newer archives can declare `channels` in the IMSA header as an ordered array of `{name, direction}` objects (`direction` is `"input"` or `"output"`). To try a custom layout without adapter weights, pass `--base --layout PATH` pointing to a standalone JSON file with that same array:

```json
[
  {"name":"listen","direction":"input"},
  {"name":"think","direction":"output"},
  {"name":"speak","direction":"output"},
  {"name":"relay","direction":"output"}
]
```

Layout rules:

- Declare at least one input and one output, up to 32 channels total.
- Channel names must be unique, 1–32 ASCII characters long, start with a letter, and contain only letters, digits, `_`, or `-`. Names are labels only—they don't train or reroute the model.
- Tick inputs and outputs are separate arrays ordered to match the schema, while each active row's `channel` field is its index in the full schema. `/config` prints the active schema, and interactive bare text or a native adapter preamble always feeds into the first declared input channel.
- Both channel embedding tensors span the full channel axis, whereas the gated output head spans only the output axis in declared output order. In an interleaved layout, an output channel therefore has a different index in the embedding tensor than in the output head. `inkspren` checks tensor shapes against both the layout and the base model when binding. LoRA passes are independent of the channel axes.

## Scheduling policy

- `--scheduling adaptive` (the default) picks projection paths for maximum throughput. Expert batching can slightly change per-row rounding as sibling routes vary.
- `--scheduling strict` keeps each row's projection arithmetic independent of active sibling channels, at a possible throughput cost.

Both policies preserve channel-local convolutions and prior-tick-only shared attention, and `/config` reports whichever policy is active.
