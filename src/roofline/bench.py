import statistics
import uuid

from roofline.backends import ollama

MIN_PREFILL_TOKEN = 100  # fewer uncached tokens than this and prefill speed is not meaningful
NUM_PREDICT = 200  # generate these many tokens for benchmarking
TEMPERATURE = 0  # pick the most common token
PROMPT = """
Modern local language model inference is fundamentally constrained by two different hardware resources depending on the phase of execution.
      During prompt processing, commonly called prefill, the server evaluates all input tokens in parallel as large matrix-matrix multiplications.
      Because the arithmetic intensity of these operations is high, prefill is typically compute-bound on consumer GPUs, meaning execution speed
      scales primarily with tensor core throughput and kernel efficiency. Once the initial prompt has been processed and the key-value cache is
      populated, the engine transitions into autoregressive decoding. In this phase, each generated token depends strictly on the previous one,
      turning matrix-matrix multiplications into matrix-vector operations.
      
      During autoregressive decode, every single output token requires streaming almost the entire set of model weights from video memory into the
      GPU's compute units. As a result, decode throughput is dominated by memory bandwidth rather than raw floating-point performance. If a
      quantized fourteen-billion-parameter model occupies roughly eight gigabytes in VRAM on a graphics card capable of three hundred and sixty
      gigabytes per second of peak memory bandwidth, the theoretical upper bound is approximately forty-five tokens per second. In practice,
      memory controller overhead, cache misses, dequantization kernels, and activation transfers push achievable performance noticeably below that
      idealized ceiling, especially at small batch sizes.
    
      The key-value cache introduces a second major source of memory pressure that grows linearly with both context length and the number of
      concurrent request slots. Even before a user sends a long document, many inference runtimes pre-allocate the full cache buffer up front to
      avoid unpredictable fragmentation or out-of-memory failures mid-generation. For standard multi-head attention models, storing keys and
      values in sixteen-bit floating point can quickly consume several gigabytes at moderate context windows. Techniques such as grouped-query
      attention, flash attention, and quantized key-value caches drastically reduce this footprint, freeing valuable VRAM for larger weights or
      longer conversations without triggering offloading.
      
      When total memory requirements exceed available VRAM, runtimes typically split the model layers between the GPU and system RAM. While this
      prevents immediate allocation failure, it creates a severe performance cliff. Every forward pass must transfer intermediate activations
      across the PCIe bus and execute the spilled layers on the CPU, whose memory bandwidth is often an order of magnitude lower than discrete
      graphics memory. Consequently, offloading even a small fraction of a model's layers can halve or quarter decode speed. Measuring both VRAM
      share and actual memory-bus utilization helps diagnose whether slow responses come from offloading, thermal throttling, or contention.
      
      Evaluating an inference stack accurately also requires separating one-time startup costs from steady-state execution. Cold runs include
      reading model weights from disk, allocating compute buffers, and swapping out previously resident models, which can dominate total latency
      by several seconds. Warm runs avoid reloading but often benefit from prefix caching, where matching leading tokens skip recomputation and
      artificially inflate reported prompt evaluation rates if only a handful of trailing tokens are actually processed. For reliable
      benchmarking, practitioners therefore perform a warm-up request first, vary the prompt prefix slightly to bypass caching on measured
      iterations, and inspect prefill and decode timings independently.
      
      Based on the passage above, explain the trade-offs between context length, cache quantization, weight quantization, and partial CPU
      offloading for a single-user workstation with limited VRAM. Organize your answer into clear sections with concrete recommendations.


"""


def normalize(raw):
    load_s = raw["load_duration_s"]
    prompt_eval_count = raw["prompt_eval_count"]
    prompt_eval_duration_s = raw["prompt_eval_duration_s"]
    eval_count = raw["eval_count"]
    eval_duration_s = raw["eval_duration_s"]
    prompt_eval_cached_count = raw["prompt_eval_cached_count"]

    ttft_s = load_s + prompt_eval_duration_s

    try:
        if prompt_eval_count - prompt_eval_cached_count < MIN_PREFILL_TOKEN:
            prefill_tps = None  # too few prompt tokens actually processed (mostly cached), number not meaningful
        else:
            prefill_tps = (prompt_eval_count - prompt_eval_cached_count) / prompt_eval_duration_s
    except ZeroDivisionError:
        prefill_tps = None

    try:
        decode_tps = eval_count / eval_duration_s
    except ZeroDivisionError:
        decode_tps = None

    benchmark = {"load_s": load_s, "ttft_s": ttft_s, "prefill_tps": prefill_tps, "decode_tps": decode_tps}
    return benchmark


def get_median(results, key):
    arr = [elem[key] for elem in results if elem[key] is not None]
    if arr:
        median = statistics.median(arr)
        return median
    else:
        return None


def run(model, runs=3, progress=None):
    # warmup
    salt = uuid.uuid4().hex
    if progress:
        progress("warm up (loads the model if required)")
    warm = ollama.generate(model, f"[{salt}]: " + PROMPT, NUM_PREDICT, TEMPERATURE)
    if not warm or 'error' in warm:
        return warm  # ollama down or bad model : stop here

    load_s = warm["load_duration_s"]

    # measure
    results = []
    for i in range(runs):
        if progress:
            progress(f"run {i + 1}/{runs}")
        salt = uuid.uuid4().hex
        raw = ollama.generate(model, f"[{salt}]: " + PROMPT, NUM_PREDICT, TEMPERATURE)
        if not raw or 'error' in raw:
            return raw
        results.append(normalize(raw))

    # take median
    ttft_s = get_median(results, "ttft_s")
    prefill_tps = get_median(results, "prefill_tps")
    decode_tps = get_median(results, "decode_tps")
    # guard 2 against any other user/process loading the model while benchmarking is running
    reloaded = any(r['load_s'] > 0.5 for r in results)

    benchmark = {"load_s": load_s, "ttft_s": ttft_s, "prefill_tps": prefill_tps, "decode_tps": decode_tps,
                 "reloaded": reloaded}

    model_weight = ollama.weight_bytes(model)
    benchmark["weight_bytes"] = model_weight

    model_list = ollama.models() or []  # ollama.models can return None hence  or []
    target_model = [elem for elem in model_list if elem['name'] == model]
    if target_model and target_model[0]["size_bytes"] > 0:
        cpu_frac = 1 - target_model[0]["vram_bytes"] / target_model[0]["size_bytes"]
    else:
        cpu_frac = None
    benchmark["cpu_frac"] = cpu_frac
    return benchmark
