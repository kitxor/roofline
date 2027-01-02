from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table

BLOCKS = "▁▂▃▄▅▆▇"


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
            runner_str = (f" {model_name}  [dim]ctx[/] {ctx or '-'} · [dim]slots[/] {parallel or '-'} · "
                          f"[dim]KV[/] {cache_k or '-'}/{cache_v or '-'} · [dim]FA[/] {flash_attn or '-'}")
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
        model_size = model['size_bytes'] / 2 ** 30
        vram_size = model['vram_bytes'] / 2 ** 30
        # 20 GB model has 11 GB sitting in VRAM
        # 11/20 = 55%, rest 45% sits in system RAM and runs on CPU, slowing down decode
        model_on_gpu = model['vram_bytes'] / model['size_bytes']

        # of the card's 12 GB how much does the model take
        # 11/12 = 92% leaving 1 GiB for everything else
        model_on_card = model['vram_bytes'] / mem_total  # model share on card.
        t.add_row(model['name'], f"{model_size:.1f} GiB", f"{model['param_size']}", f"{vram_size:.1f} GiB",
                  f"{model['kv_bytes'] / 2 ** 20:.0f} MiB" if model['kv_bytes'] else "",
                  str(model['ctx']) if model['ctx'] is not None else "", f"{model_on_gpu:.0%}", f"{model_on_card:.0%}",
                  f"{model['spill'] / 2 ** 30:.1f} GiB" if model['spill'] > 0 else "", )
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
        parts.append(Panel(Group(t, "", " [bold]Runner[/]", *runner_info), title='Processes', expand=False))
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


def bench_panel(model, result, bandwidth):
    if result["weight_bytes"] is None:
        ceiling = None
        ceiling_str = f"{'Ceiling:':<11} {'-':>6}"
    else:
        ceiling = bandwidth * 1e9 / result['weight_bytes']
        ceiling_str = f"{'Ceiling:':<11} {ceiling:>6.0f} tok/s"

    load = result['load_s']
    if load is None:
        load_str = "[dim]Load: -[/]"
    elif load < 0.1:
        load_str = f"[dim]Load: {load:.1f} s (already loaded)[/]"
    else:
        load_str = f"[dim]Load: {load:.1f} s (cold load during warm-up)[/]"

    ttft = result['ttft_s']
    if ttft is not None:
        ttft_str = f"{'TTFT:':<11} {ttft * 1000:>6.0f} ms"
    else:
        ttft_str = f"{'TTFT:':<11} {'-':>6}"

    prefill = result['prefill_tps']
    if prefill is not None:
        prefill_str = f"{'Prefill:':<11} {prefill:>6.0f} tok/s"
    else:
        prefill_str = f"{'Prefill:':<11} {'-':>6}"

    decode = result['decode_tps']
    if decode is not None:
        decode_str = f"{'Decode:':<11} {decode:>6.1f} tok/s"
    else:
        decode_str = f"{'Decode:':<11} {'-':>6}"

    if decode is None or ceiling is None:
        efficiency_str = f"{'Efficiency:':<11} {'-':>6}"
    else:
        efficiency = decode / ceiling
        efficiency_str = f"{'Efficiency:':<11} {efficiency:>6.0%}  {bar(efficiency)}"

    lines = [ttft_str, prefill_str, decode_str, ceiling_str, efficiency_str, "", load_str]
    reloaded = result["reloaded"]
    if reloaded:
        lines.append(
            "[yellow]warning: model was reloaded during the runs (another Ollama client?); TTFT is unreliable[/]")

    if result["cpu_frac"] is not None and result["cpu_frac"] > 0:
        cpu_frac_str = f"[dim]Note: {result['cpu_frac']:>.0%} of the model is on the CPU; that's why efficiency is low[/]"
        lines.append(cpu_frac_str)

    show = "\n".join(lines)
    panel = Panel(show, title=f'Benchmark · {model}', expand=False)

    return panel
