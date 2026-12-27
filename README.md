# roofline

A profiler for your locally running models. 

`roofline` is a CLI that reads your GPU's (currently only NVIDIA) stats and the loaded models
and puts them side by side.  For example: what's using VRAM, how much of
each model is actually on the GPU, and the memory bandwidth ceiling that limits
how fast tokens can be generated etc.

![roofline demo: snapshot, live view while generating, benchmark](https://raw.githubusercontent.com/kitxor/roofline/main/docs/demo.gif)

## Example

RTX 3060 12 GB with `qwen3:14b` loaded in Ollama, while it's generating:

```
╭────────── NVIDIA GeForce RTX 3060 ───────────╮
│ Temp:      66 °C                             │
│ Power:     ━━━━━━━━━━  170 / 170 W (100%)    │
│ VRAM:      ━━━━━━━━━─  10.6 / 12.0 GiB (88%) │
│                                              │
│ GPU:        99%                              │
│ Mem-bus:   100%                              │
│ Bandwidth: 360 GB/s ceiling                  │
╰──────────────────────────────────────────────╯
╭────────────────────── Processes ──────────────────────╮
│  Process      │   PID │ Model Name │ Used GPU Memory  │
│ ──────────────┼───────┼────────────┼───────────────── │
│  llama-server │ 31409 │ qwen3:14b  │        9070 MiB  │
│  Xorg         │  2438 │            │         979 MiB  │
│  gnome-shell  │  2606 │            │          66 MiB  │
│                                                       │
│  Runner                                               │
│  qwen3:14b  ctx 4096 · slots 1 · KV q8_0/q8_0 · FA on │
╰───────────────────────────────────────────────────────╯
╭───────────────────────────────────────── Models ──────────────────────────────────────────╮
│  Model     │    Size │ Param │    VRAM │      KV │  Ctx │ On GPU* │ Card share** │ Spill  │
│ ───────────┼─────────┼───────┼─────────┼─────────┼──────┼─────────┼──────────────┼─────── │
│  qwen3:14b │ 8.7 GiB │ 14.8B │ 8.7 GiB │ 340 MiB │ 4096 │    100% │          73% │        │
│ * share of the model in VRAM; <100% = spilled to CPU                                      │
│ ** share of total VRAM                                                                    │
╰───────────────────────────────────────────────────────────────────────────────────────────╯
```

In the terminal, values are colored green / yellow / red by health (temperature,
power, VRAM). In watch mode (`-w`), GPU and Mem-bus also get a sparkline of the
last 30 samples.

## Install

```sh
uv tool install roofline     # or: pipx install roofline / pip install roofline
```

Or try it without installing:

```sh
uvx roofline
```

## Usage

```sh
roofline              # one snapshot
roofline -w           # live view, refreshes every second until Ctrl-C
roofline -w -n 0.5    # live view, refresh every 0.5 s
roofline bench qwen2.5:7b        # benchmark a model (warm-up + 3 runs)
roofline bench qwen2.5:7b -r 5   # 5 measured runs
```

Run `roofline -w` in one terminal while you chat with a model in another, and
watch GPU util, memory-bus util and power jump while it generates.

## Requirements

- Linux
- An NVIDIA GPU with the driver installed (`nvidia-smi` works)
- Python 3.10+
- [Ollama](https://ollama.com) running locally, if you want the model info.
  Without it, you still get the GPU and per-process stats.

## What it shows

**GPU**
- Name, temperature, power draw against the power limit (with a usage bar)
- VRAM used / total (with a usage bar)
- GPU util and memory-bus util, with a sparkline history in watch mode
- **Bandwidth ceiling**: the peak memory bandwidth of the card, computed as
  `bus width (bytes per transfer) x effective memory data rate (transfers per second)`. 
  Example: RTX 3060 bandwidth ceiling =  360 GB/s.

**Processes**
- VRAM used by every process on the GPU
- Ollama's `llama-server` runner processes are labelled with the model they're
  serving
- **Runner**: the config each `llama-server` was started with, read from its
  command line:
  - `ctx`: context size in tokens (`-c`). The KV cache for all of it is
    reserved in VRAM when the model loads, even before you type anything.
  - `slots`: parallel request slots (`-np`). The context is shared out
    across them.
  - `KV`: data type of the K and V cache (`--cache-type-k/v`). `q8_0` takes
    about half the VRAM of `f16`.
  - `FA`: flash attention (`--flash-attn`). Ollama needs it on before it
    allows a quantized KV cache.
  - `-` means the flag wasn't passed, so llama-server's default applies.

**Ollama models** (from `/api/ps`)
- Size, parameter count, VRAM used, context length
- **KV**: estimated size of the KV cache, i.e. how much of the VRAM is reserved
  for context rather than weights. Computed from the model's architecture (from
  `/api/show`) and the runner's context size and cache type:
  `layers × kv_heads × (key_len × K bytes + value_len × V bytes) × ctx`.
  For hybrid models (e.g. Qwen3.5) only the full-attention layers are counted.
  Empty when the runner config or metadata isn't available.
- **On GPU**: how much of the model is in VRAM. Below 100% means part of it
  spilled to system RAM and runs on the CPU.
- **Card share**: how much of the card's total VRAM the model takes, i.e. how
  much room is left for a second model or a longer context.
- **Spill**: how many GiB ended up in system RAM
- Says so explicitly when Ollama isn't running or no model is loaded

## Benchmark

`roofline bench MODEL` measures how fast an Ollama model actually runs on your
card, and how close it gets to the bandwidth ceiling. Same RTX 3060:

```
╭──── Benchmark · qwen2.5:7b ────╮
│ TTFT:          336 ms          │
│ Prefill:      2266 tok/s       │
│ Decode:       64.9 tok/s       │
│ Ceiling:        77 tok/s       │
│ Efficiency:    84%  ━━━━━━━━── │
│                                │
│ Load: 0.0 s (already loaded)   │
╰────────────────────────────────╯
```

It sends one warm-up request (which loads the model if needed), then N measured
runs (default 3) of the same ~760-token prompt, generating 200 tokens each with
temperature 0. Each request gets a random prefix so the prompt cache can't skip
the prefill. Numbers are the median of the runs, taken from Ollama's own
timings.

- **TTFT**: time to first token, i.e. how long you wait before text starts
  appearing (prompt processing plus any load time)
- **Prefill**: how fast the prompt is processed, in tokens/s. Compute-bound,
  so it's usually far higher than decode.
- **Decode**: how fast new tokens are generated, in tokens/s
- **Ceiling**: the fastest decode can possibly be on this card:
  `bandwidth ÷ model weight bytes` (the size of the GGUF file).
  Example: 360 GB/s ÷ 4.68 GB ≈ 77 tok/s.
- **Efficiency**: measured decode as a % of the ceiling. It never reaches 100%,
  because each token also reads the KV cache and pays kernel overheads. A very
  low value usually means part of the model spilled to the CPU.
- **Load**: time to load the model into VRAM during the warm-up; not counted
  in the other numbers.

It also warns you when the numbers might be off:
- A note before the run when **other models are loaded**: they share the GPU,
  and Ollama may have to swap one out to make room.
- A yellow warning when the model was **reloaded during the runs**, usually
  because another Ollama client used a different model at the same time. TTFT
  is unreliable then; run it again.

## Reading the numbers

When a model generates text, each new token has to read
essentially all of the model's weights from VRAM. So decode speed is capped by
memory bandwidth, not compute: roughly `bandwidth ÷ bytes read per token`. A
model with ~8 GiB of weights on a 360 GB/s card can't go much faster than about
40 tokens/s, no matter how fast the GPU cores are. That cap is the "roof".

**GPU util % is not load.** It's the percentage of time any kernel was
running, so a tiny kernel running constantly shows 100%. Look at power draw
against the limit for a better sense of how hard the GPU is working.

**Spill is the big one.** If a model doesn't fit in VRAM, Ollama puts the rest
in system RAM and runs those layers on the CPU. System RAM is many times slower
than VRAM, so even a small spill can slow decode down a lot. 
Fixes: smaller quantization, shorter context, or a smaller model.

## Roadmap

- [x] Live view (`--watch`)
- [x] Tables for processes and models
- [x] Colors, usage bars and sparklines for the live view
- [x] Show the runner's config: context size, KV cache type, flash attention,
      parallel slots
- [x] KV cache size per model
- [x] Benchmark: time to first token, prefill tok/s, decode tok/s
- [x] Efficiency: measured decode speed as a % of the bandwidth ceiling
- [ ] AMD GPUs

## License

MIT
