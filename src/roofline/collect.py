from pathlib import Path

from roofline import gpu, kv
from roofline.backends import llama_cpp, ollama


_metadata_cached = {}
def collect(h):
    # collects the model level information
    # collect Ollama models
    props = {}
    raw_list_ollama_models = ollama.models()
    props["ollama_up"] = raw_list_ollama_models is not None
    list_ollama_models = raw_list_ollama_models or []

    gguf_path_to_model = {}
    dims_by_model = {}
    for m in list_ollama_models:
        model_name = m["name"]
        if model_name not in _metadata_cached: # not found in cache
            model_meta = ollama.metadata(model_name) # fetch
            if model_meta is not None:
                _metadata_cached[model_name] = model_meta # cache
        else:
            model_meta = _metadata_cached[model_name]
        dims_by_model[model_name] = kv.dims(model_meta)
        model_gguf_path = ollama.gguf_path(model_meta)
        if model_gguf_path:
            gguf_path_to_model[model_gguf_path] = model_name

    # collect GPU processes
    props["gpu"] = gpu.dynamic(h)
    procs = gpu.procs(h)
    proc_details = []
    for p in procs:
        try:
            pname = Path(f"/proc/{p.pid}/comm").read_text().strip()
        except OSError:
            continue
        model_label = None
        runner = None
        if pname == "llama-server":
            args = llama_cpp.runner_args(p.pid)
            gguf_path = llama_cpp.flag_value(args, "--model")
            if gguf_path:
                model_label = gguf_path_to_model.get(gguf_path)
            runner = {
                "ctx": llama_cpp.flag_value(args, "-c"), # context length in tokens
                "parallel": llama_cpp.flag_value(args, "-np"), # number of requests llama sever can run in parallel
                "cache_k": llama_cpp.flag_value(args, "--cache-type-k"), # f16/q8_0/q4_0 etc.
                "cache_v": llama_cpp.flag_value(args, "--cache-type-v"), # f16/q8_0/q4_0 etc.
                "flash_attn": llama_cpp.flag_value(args, "--flash-attn"),
            }
        proc_details.append(
            {"pname": pname, "pid": p.pid, "model_label": model_label, "used_gpu_memory": p.usedGpuMemory,
             "runner": runner,
             })

    props["procs"] = proc_details

    # collect runner by models
    runner_by_model = {}
    for p in proc_details:
        if p["runner"] and p["model_label"]:
            runner_by_model[p["model_label"]] = p["runner"]

    # combine everything, Ollama + GPU + runners
    model_details = []
    for m in list_ollama_models:
        #  m: {"name": name, "size_bytes": size_bytes, "param_size": param_size, "vram_bytes": vram_bytes, "ctx": ctx})
        name = m["name"]
        size_bytes = m["size_bytes"]
        param_size, vram_bytes, ctx = m["param_size"], m["vram_bytes"], m["ctx"]
        spill = size_bytes - vram_bytes
        kv_bytes = kv.cache_bytes(dims_by_model.get(name), runner_by_model.get(name))
        model_details.append(
            {"name": name, "size_bytes": size_bytes, "param_size": param_size, "vram_bytes": vram_bytes, "ctx": ctx,
             "spill": spill, "kv_bytes": kv_bytes, })

    props["models"] = model_details
    return props
