import argparse
import time
from collections import deque
from pathlib import Path

import pynvml as nv
import requests
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

console = Console(highlight=False)

OLLAMA_HOST = "http://localhost:11434"
BLOCKS = "▁▂▃▄▅▆▇"

# q8_0 : 32 values @ 8 bits each -> 32 bytes + 2 bytes for scale = 34 bytes
# q4_0 : 32 values @ 4 bits each -> 16 bytes + 2 bytes for scale = 18 bytes
# f16 : no blocks no scale only 2 bytes per value

KV_BYTES = {"f16":2, "q8_0":34/32, "q4_0":18/32} # --bytes per stored value by --cache type


def level(value, warn, crit):
    if value < warn:
        return 'green'
    elif warn <= value < crit:
        return 'yellow'
    else:
        return 'red'


def bar(fraction, width=10):
    fraction = min(max(fraction, 0), 1)
    filled = round(fraction * width)
    return "━" * filled + "[dim]" + "─" * (width - filled) + "[/]"


def sparkline(values):
    arr = []
    for v in values:
        idx = round(v / 100 * 6)
        idx = min(max(idx, 0), 6)
        arr.append(BLOCKS[idx])
    result = "".join(arr)
    return result


def gpu_static(h):
    name = nv.nvmlDeviceGetName(h)
    limit = nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000
    bus = nv.nvmlDeviceGetMemoryBusWidth(h)  # bits
    mclk = nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM)  # MHz
    bw = bus / 8 * mclk * 1e6 * 2 / 1e9  # GB/s
    props = {"name": name, "limit": limit, "bandwidth": bw}
    return props


def ollama_models(host=OLLAMA_HOST):
    try:
        res = requests.get(f"{host}/api/ps", timeout=2)
        models = res.json()["models"]
        return models
    except OSError:
        return None


def runner_args(pid):
    # tr '\0' ' ' < /proc/21399/cmdline; echo
    try:
        full_cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []

    arg_list = full_cmd.split(b"\0")  # args are separated by null bytes
    result = [elem.decode() for elem in arg_list]
    return result

    # SAMPLE CMD  OUTPUT
    # /usr/local/lib/ollama/llama-server 
    # --model /usr/share/ollama/.ollama/models/blobs/sha256-a8cc1361f3145dc01f6d77c6c82c9116b9ffe3c97b34716fe20418455876c40e 
    # --port 34757 --host 127.0.0.1 --no-webui --offline -c 4096 -np 1 --log-verbosity 4 
    # --no-log-prefix --no-log-timestamps --no-jinja --chat-template chatml 
    # --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on -b 512 -ub 512 --context-shift --keep 4  


def flag_value(args, flag):
    if flag not in args:
        return None
    idx = args.index(flag)
    if idx + 1 < len(args):
        return args[idx + 1]
    return None


def model_show(name, host=OLLAMA_HOST):
    try:
        res = requests.post(f"{host}/api/show", json={"model": name}, timeout=2)
        res_json = res.json()
        return res_json
    except (OSError, ValueError):
        return None


def model_blob(model_meta):
    if model_meta:
        response_list = model_meta.get("modelfile", "").splitlines()
        for line in response_list:
            if line.startswith("FROM /"):
                tok = line[5:].strip()
                return tok
    else:
        return None

def kv_dims(model_meta):
    if not model_meta:
        return None
    info = model_meta.get("model_info", {})
    arch = info.get("general.architecture")
    if arch is None:
        return None
    block_count = info.get(f"{arch}.block_count")
    attn_head_count = info.get(f"{arch}.attention.head_count")
    attn_head_count_kv = info.get(f"{arch}.attention.head_count_kv")
    embedding_length = info.get(f"{arch}.embedding_length")
    if None in (block_count, attn_head_count, attn_head_count_kv, embedding_length):
        return None
    key_len = info.get(f"{arch}.attention.key_length") or (embedding_length  // attn_head_count)
    value_len = info.get(f"{arch}.attention.value_length") or (embedding_length  // attn_head_count)
    interval = info.get(f"{arch}.full_attention_interval")
    if interval:
        layers = block_count // interval
    else:
        layers = block_count
    return {"layers": layers, "kv_heads": attn_head_count_kv, "key_len": key_len, "value_len": value_len}

def kv_cache_bytes(dims, runner):
    if None in (dims, runner):
        return None
    if runner['ctx']:
        ctx = int(runner['ctx'])
    else:
        return None
    bytes_k = KV_BYTES.get(runner["cache_k"] or "f16")
    bytes_v = KV_BYTES.get(runner["cache_v"] or "f16")
    if None in (bytes_v, bytes_k):
        return None
    # {"layers": layers, "kv_heads": attn_head_count_kv, "key_len": key_len, "value_len": value_len}

    per_token = dims["layers"] * dims["kv_heads"] * (dims["key_len"] * bytes_k +  dims["value_len"] * bytes_v)
    return ctx * per_token

def proc_table(snap):
    t = Table(box=box.MINIMAL, show_edge=False)
    t.add_column('Process')
    t.add_column('PID', justify='right')
    t.add_column('Model Name')
    t.add_column('Used GPU Memory', justify='right')
    proc_list = snap.get("procs")
    for proc in proc_list:
        used_gpu_memory = (proc['used_gpu_memory'] or 0) / 2 ** 20  # use MiB here not GiB; most processes run in MBs
        t.add_row(proc['pname'], f"{proc['pid']}", f"{proc['model_label'] or ''}", f"{used_gpu_memory:.0f} MiB")

    return t


def runner_lines(snap):
    lines = []
    for proc in snap["procs"]:
        if proc["runner"]:
            if proc["model_label"]:
                model_name = proc["model_label"]
            else:
                model_name = str(proc["pid"])
            runner = proc["runner"]
            ctx = runner["ctx"]
            parallel = runner["parallel"]
            cache_k = runner["cache_k"]
            cache_v = runner["cache_v"]
            flash_attn = runner["flash_attn"]
            # <ai code start>
            runner_str = (f" {model_name}  [dim]ctx[/] {ctx or '-'} · [dim]slots[/] {parallel or '-'} · "
                          f"[dim]KV[/] {cache_k or '-'}/{cache_v or '-'} · [dim]FA[/] {flash_attn or '-'}")
            # <ai code end>
            lines.append(runner_str)
        else:
            continue
    return lines


def model_table(model_list, mem_total):
    t = Table(box=box.MINIMAL, show_edge=False,
              caption="* share of the model in VRAM; <100% = spilled to CPU\n** share of total VRAM",
              caption_justify='left')
    t.add_column('Model', no_wrap=True)
    t.add_column('Size', justify='right')
    t.add_column('Param', justify='right')
    t.add_column('VRAM', justify='right')
    t.add_column('KV', justify='right')
    t.add_column('Ctx', justify='right')
    t.add_column('On GPU*', justify='right')
    t.add_column('Card share**', justify='right')
    t.add_column('Spill', justify='right')


    for model in model_list:
        model_size = model['size'] / 2 ** 30
        vram_size = model['vram'] / 2 ** 30
        # 20 GB model has 11 GB sitting in VRAM 
        # 11/20 = 55%, rest 45% sits in system RAM and runs on CPU, slowing down decode
        model_on_gpu = model['vram'] / model['size']

        # of the card's 12 GB how much does the model take
        # 11/12 = 92% leaving 1 GiB for everything else
        model_on_card = model['vram'] / mem_total  # model share on card.
        t.add_row(model['name'], f"{model_size:.1f} GiB", f"{model['param_size']}", f"{vram_size:.1f} GiB",
                  f"{model['kv_bytes'] / 2 ** 20:.0f} MiB" if model['kv_bytes'] else "",
                  str(model['context_length']), f"{model_on_gpu:.0%}", f"{model_on_card:.0%}",
                  f"{model['spill'] / 2 ** 30:.1f} GiB" if model['spill'] > 0 else "",)
    return t


def render(static, snap, history):
    parts = []

    name = static["name"]
    limit = static["limit"]
    bandwidth = static["bandwidth"]
    g = snap["gpu"]
    temp = g["temp"]
    power = g["power"]
    mem_used = g["mem_used"]
    mem_total = g["mem_total"]
    gpu_util = g["gpu_util"]
    mem_bus_util = g["mem_bus_util"]
    if history:
        spark_gpu = sparkline(history["gpu"])
        spark_mem_bus = sparkline(history["mem_bus_util"])
    else:
        spark_gpu = ""
        spark_mem_bus = ""

    core_metric = []
    level_temp = level(temp, 75, 85)
    core_metric.append(f"{'Temp:':<10} [{level_temp}]{temp}[/] °C")

    power_pct = power / limit
    power_c = level(power_pct * 100, 95, 101)
    core_metric.append(
        f"{'Power:':<10} [{power_c}]{bar(power_pct)}[/]  [{power_c}]{power:.0f}[/] / {limit:.0f} W ({power_pct:.0%})")

    vram_pct = mem_used / mem_total
    vram_c = level(vram_pct * 100, 85, 95)
    core_metric.append(
        f"{'VRAM:':<10} [{vram_c}]{bar(vram_pct)}[/]  [{vram_c}]{mem_used / 2 ** 30:.1f}[/] / {mem_total / 2 ** 30:.1f} GiB ({vram_pct:.0%})")

    core_metric.append("")
    core_metric.append(f"{'GPU:':<10} {gpu_util:>3}%  {spark_gpu}")
    core_metric.append(f"{'Mem-bus:':<10} {mem_bus_util:>3}%  {spark_mem_bus}")
    core_metric.append(f"{'Bandwidth:':<10} {bandwidth:.0f} GB/s ceiling")

    core_metric = "\n".join(core_metric)
    parts.append(Panel(core_metric, title=name, expand=False))

    t = proc_table(snap)
    runner_info = runner_lines(snap)
    if runner_info:
        # <ai code start>
        parts.append(Panel(Group(t, "", " [bold]Runner[/]", *runner_info), title='Processes', expand=False))
        # <ai code end>
    else:
        parts.append(Panel(t, title='Processes', expand=False))
    model_list = snap.get("models")
    if not snap["ollama_up"]:
        parts.append(Panel("Ollama is not running", title='Models', expand=False))

    elif not model_list:
        parts.append(Panel("No models loaded", title='Models', expand=False))
    else:
        t = model_table(model_list, mem_total)
        parts.append(Panel(t, title='Models', expand=False))

    return Group(*parts)


def collect(h):
    props = {}
    raw_list_ollama_models = ollama_models()
    props["ollama_up"] = raw_list_ollama_models is not None
    list_ollama_models = raw_list_ollama_models or []

    blob_to_model = {}
    dims_by_model = {}
    for m in list_ollama_models:
        model_name = m["name"]
        model_meta = model_show(model_name)
        dims_by_model[model_name] = kv_dims(model_meta)
        model_blob_name = model_blob(model_meta)
        if model_blob_name:
            blob_to_model[model_blob_name] = model_name


    temp = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
    power = nv.nvmlDeviceGetPowerUsage(h) / 1000  # mW -> W
    mem = nv.nvmlDeviceGetMemoryInfo(h)
    util = nv.nvmlDeviceGetUtilizationRates(h)
    # store GPU props here. 
    props["gpu"] = {"temp": temp, "power": power, "mem_used": mem.used,
                    "mem_total": mem.total, "gpu_util": util.gpu, "mem_bus_util": util.memory}

    procs = nv.nvmlDeviceGetComputeRunningProcesses(h) + nv.nvmlDeviceGetGraphicsRunningProcesses(h)
    proc_details = []
    for p in procs:
        pname = open(f"/proc/{p.pid}/comm").read().strip()
        model_label = None
        runner = None
        if pname == "llama-server":
            args = runner_args(p.pid)
            blob = flag_value(args, "--model")
            if blob:
                model_label = blob_to_model.get(blob)
            runner = {
                "ctx": flag_value(args, "-c"),
                "parallel": flag_value(args, "-np"),
                "cache_k": flag_value(args, "--cache-type-k"),
                "cache_v": flag_value(args, "--cache-type-v"),
                "flash_attn": flag_value(args, "--flash-attn"),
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
        kv_bytes = kv_cache_bytes(dims_by_model.get(name), runner_by_model.get(name))
        model_details.append(
            {"name": name, "size": size, "param_size": param_size, "vram": vram, "context_length": context_length,
             "spill": spill, "kv_bytes": kv_bytes,})

    props["models"] = model_details
    return props


def main():
    history = {"gpu": deque(maxlen=30), "mem_bus_util": deque(maxlen=30)}
    parser = argparse.ArgumentParser(description="Profile local LLM inference on NVIDIA GPUs")
    parser.add_argument('-w', '--watch', action='store_true', help='refresh live stats until Ctrl-C')
    parser.add_argument('-n', '--interval', type=float, default=1.0, metavar='SECONDS',
                        help='refresh live stats in watch mode (default: 1.0)')

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error('interval must be > 0')

    nv.nvmlInit()
    try:
        h = nv.nvmlDeviceGetHandleByIndex(0)
        static = gpu_static(h)
        if args.watch:
            try:
                with Live(console=console, auto_refresh=False) as live:
                    while True:
                        props = collect(h)

                        history["gpu"].append(props["gpu"]["gpu_util"])
                        history["mem_bus_util"].append(props["gpu"]["mem_bus_util"])

                        live.update(render(static, props, history), refresh=True)
                        time.sleep(args.interval)
            except KeyboardInterrupt:
                return
        else:
            console.print(render(static, collect(h), history))

    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    main()
