# roofline

A profiler for your locally running models. 

`roofline` is a CLI that reads your GPU's (currently only NVIDIA) stats and the loaded models
and puts them side by side.  For example: what's using VRAM, how much of
each model is actually on the GPU, and the memory bandwidth ceiling that limits
how fast tokens can be generated etc.

## Example

RTX 3060 12 GB with `qwen3:14b` loaded in Ollama:

```
NAME: NVIDIA GeForce RTX 3060 | temp: 38 degree celsius | power: 27/limit: 170 W
VRAM: 10.4/12.0 GiB (87%) | GPU: 41% | mem-bus: 14%
Bandwidth ceiling: 360 GB/s
llama-server pid: 18924 | Model Label: qwen3:14b | used GPU Memory 9064.0 MiB
Xorg pid: 2475 | used GPU Memory 956.7 MiB
gnome-shell pid: 2639 | used GPU Memory 61.7 MiB
qwen3:14b | 8.7 GiB | GPU 100% | ctx: 4096 | param size: 14.8B
SPILL: there is no spill
```

## Install

```sh
uv tool install roofline     # or: pipx install roofline / pip install roofline
roofline
```

Or try it without installing:

```sh
uvx roofline
```

## Requirements

- Linux
- An NVIDIA GPU with the driver installed (`nvidia-smi` works)
- Python 3.10+
- [Ollama](https://ollama.com) running locally, if you want the model info.
  Without it, you still get the GPU and per-process stats.

## What it shows

**GPU**
- Name, temperature, power draw against the power limit
- VRAM used / total
- GPU util and memory-bus util
- **Bandwidth ceiling**: the peak memory bandwidth of the card, computed as
  `bus width (bytes per transfer) x effective memory data rate (transfer per second)`. 
  Example: RTX 3060 bandwidth ceiling =  360 GB/s.

**Processes**
- VRAM used by every process on the GPU
- Ollama's `llama-server` runner processes are labelled with the model they're
  serving

**Ollama models** (from `/api/ps`)
- Size, share of the model on the GPU, context length, parameter count
- A warning when part of the model has spilled from the GPU into system RAM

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

- [ ] Show the runner's config: context size, KV cache type, flash attention,
      parallel slots
- [ ] Benchmark: time to first token, prefill tok/s, decode tok/s
- [ ] Efficiency: measured decode speed as a % of the bandwidth ceiling
- [ ] Nicer terminal UI
- [ ] AMD GPUs

## License

MIT
