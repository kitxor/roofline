from pathlib import Path

from roofline import gpu, kv
from roofline.backends import llama_cpp, ollama


def collect(h):
    props = {}
    raw_list_ollama_models = ollama.models()
    props["ollama_up"] = raw_list_ollama_models is not None
    list_ollama_models = raw_list_ollama_models or []

    blob_to_model = {}
    dims_by_model = {}
    for m in list_ollama_models:
        model_name = m["name"]
        model_meta = ollama.metadata(model_name)
        dims_by_model[model_name] = kv.dims(model_meta)
        model_blob_name = ollama.gguf_path(model_meta)
        if model_blob_name:
            blob_to_model[model_blob_name] = model_name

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
            blob = llama_cpp.flag_value(args, "--model")
            if blob:
                model_label = blob_to_model.get(blob)
            runner = {
                "ctx": llama_cpp.flag_value(args, "-c"),
                "parallel": llama_cpp.flag_value(args, "-np"),
                "cache_k": llama_cpp.flag_value(args, "--cache-type-k"),
                "cache_v": llama_cpp.flag_value(args, "--cache-type-v"),
                "flash_attn": llama_cpp.flag_value(args, "--flash-attn"),
            }
        proc_details.append(
            {"pname": pname, "pid": p.pid, "model_label": model_label, "used_gpu_memory": p.usedGpuMemory,
             "runner": runner,
             })

    props["procs"] = proc_details

    runner_by_model = {}
    for p in proc_details:
        if p["runner"] and p["model_label"]:
            runner_by_model[p["model_label"]] = p["runner"]

    model_details = []
    for m in list_ollama_models:
        name = m["name"]
        size = m["size"]
        param_size, vram, context_length = m["details"]["parameter_size"], m["size_vram"], m["context_length"]
        spill = size - vram
        kv_bytes = kv.cache_bytes(dims_by_model.get(name), runner_by_model.get(name))
        model_details.append(
            {"name": name, "size": size, "param_size": param_size, "vram": vram, "context_length": context_length,
             "spill": spill, "kv_bytes": kv_bytes, })

    props["models"] = model_details
    return props
