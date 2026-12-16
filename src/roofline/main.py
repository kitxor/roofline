import pynvml as nv
import requests
from pathlib import Path
import argparse
import time


OLLAMA_HOST = "http://localhost:11434"


def gpu_static(h):
    name  = nv.nvmlDeviceGetName(h)
    limit = nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000
    bus  = nv.nvmlDeviceGetMemoryBusWidth(h) # bits
    mclk = nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM)  # MHz
    bw   = bus / 8 * mclk * 1e6 * 2 / 1e9        # GB/s
    props = {"name": name,  "limit": limit, "bandwidth": bw}
    return props

def ollama_models(host=OLLAMA_HOST):
    try:
        res = requests.get(f"{host}/api/ps", timeout=2)
        models = res.json()["models"]
        return models
    except OSError:
        return None

def runner_blob(pid):
    # tr '\0' ' ' < /proc/21399/cmdline; echo
    full_cmd = Path(f"/proc/{pid}/cmdline").read_bytes()

    arg_list = full_cmd.split(b"\0") #args are separated by null bytes
    arg_list = [arg.decode() for arg in arg_list]

    # SAMPLE CMD  OUTPUT
    # /usr/local/lib/ollama/llama-server 
    # --model /usr/share/ollama/.ollama/models/blobs/sha256-a8cc1361f3145dc01f6d77c6c82c9116b9ffe3c97b34716fe20418455876c40e 
    # --port 34757 --host 127.0.0.1 --no-webui --offline -c 4096 -np 1 --log-verbosity 4 
    # --no-log-prefix --no-log-timestamps --no-jinja --chat-template chatml 
    # --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on -b 512 -ub 512 --context-shift --keep 4  

    if "--model" in arg_list:
        idx = arg_list.index("--model")
        # the part we care about:  --model /usr/share/ollama/.ollama/models/blobs/sha256-a8cc1361f3145dc01f6d77c6c82c9116b9ffe3c97b34716fe20418455876c40e 
        return arg_list[idx+1]
    else:
        return None
   
def model_blob(name, host=OLLAMA_HOST):
    try:
        res = requests.post(f"{host}/api/show", json={"model":name}, timeout=2)
        res_json = res.json()
        response_list = res_json.get("modelfile", "").splitlines()
        for line in response_list:
            if line.startswith("FROM /"):
                tok = line[5:].strip()
                return tok
    except OSError:
        return None


def render(static, snap):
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

    print("Overall GPU figures")
    print(f"Name: {name} | Temp: {temp} degree celsius | Power: {power:.0f} / Limit: {limit:.0f} W")
    print(f"VRAM: {mem_used/2**30:.1f}/{mem_total/2**30:.1f} GiB ({mem_used/mem_total:.0%}) | GPU: {gpu_util}% | Mem-bus: {mem_bus_util}%")
    print(f"Bandwidth ceiling: {bandwidth:.0f} GB/s")

    print("\nProcess Level figures")
    proc_list = snap.get("procs")
    for proc in proc_list:
        used_gpu_memory = (proc['used_gpu_memory'] or 0)/2**20 # use MiB here not GiB; most processes run in MBs
        if proc['model_label']:
            print(f"Process: {proc['pname']} | PID: {proc['pid']} | Model Name: {proc['model_label']} | Used GPU memory: {used_gpu_memory:.1f} MiB")
        else: # print procs without the model
            print(f"Process: {proc['pname']} | PID: {proc['pid']} | Used GPU memory: {used_gpu_memory:.1f} MiB")

    print("\nModel Level Figures")
    model_list = snap.get("models")

    if not snap["ollama_up"]:
        print("Ollama is not running")
    elif not model_list:
        print("No models loaded")
    else:
        for model in model_list:
            model_size = model['size']/2**30
            vram_size = model['vram']/2**30
            # 20 GB model has 11 GB sitting in VRAM 
            # 11/20 = 55%, rest 45% sits in system RAM and runs on CPU, slowing down decode
            model_on_gpu = model['vram']/model['size']

            # of the card's 12 GB how much does the model take
            # 11/12 = 92% leaving 1 GiB for everything else
            model_on_card= model['vram']/mem_total # model share on card.

            if model['spill'] > 0:
                print(f"Model name: {model['name']} | Model size: {model_size:.1f} GiB | " 
                      f"Parameter size: {model['param_size']} | VRAM: {vram_size:.1f} GiB | "
                      f"Context length: {model['context_length']} | Model usage on GPU: {model_on_gpu:.0%}" 
                      f" | Model usage on card: {model_on_card:.0%} | Spill: {model['spill']/2**30:.1f} GiB, expect slow decode")
            else:
                print(f"Model name: {model['name']} | Model size: {model_size:.1f} GiB | Parameter size: {model['param_size']}" 
                      f" | VRAM: {vram_size:.1f} GiB | Context length: {model['context_length']} | Model usage on GPU: {model_on_gpu:.0%} | "
                      f"Model usage on card: {model_on_card:.0%} | Spill: No Spill")

            
def collect(h):
    props = {}
    raw_list_ollama_models = ollama_models()
    props["ollama_up"] = raw_list_ollama_models is not None
    list_ollama_models = raw_list_ollama_models or []


    blob_to_model = {}
    for m in list_ollama_models:
        model_blob_name = model_blob(m["name"])
        if model_blob_name:
            blob_to_model[model_blob_name] = m["name"]
    
    temp  = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
    power = nv.nvmlDeviceGetPowerUsage(h) / 1000 # mW -> W
    mem   = nv.nvmlDeviceGetMemoryInfo(h)
    util  = nv.nvmlDeviceGetUtilizationRates(h)
    # store GPU props here. 
    props["gpu"] = {"temp": temp, "power": power, "mem_used": mem.used, 
                    "mem_total": mem.total, "gpu_util": util.gpu, "mem_bus_util": util.memory }

    procs = nv.nvmlDeviceGetComputeRunningProcesses(h) + nv.nvmlDeviceGetGraphicsRunningProcesses(h)
    proc_details = []
    for p in procs:
        pname =  open(f"/proc/{p.pid}/comm").read().strip()

        model_label = None
        if pname == "llama-server":
            blob = runner_blob(p.pid)
            if blob:
                model_label = blob_to_model.get(blob)
        proc_details.append({"pname": pname, "pid": p.pid, "model_label":model_label, "used_gpu_memory":p.usedGpuMemory})
    
    props["procs"] = proc_details



    model_details = []
    for m in list_ollama_models:
        name = m["name"]
        size = m["size"]
        param_size, vram, context_length = m["details"]["parameter_size"], m["size_vram"], m["context_length"]
        spill = size - vram
        model_details.append({"name": name, "size": size, "param_size": param_size, "vram": vram, "context_length": context_length, "spill": spill})
    
    props["models"] = model_details
    return props



def main():
    parser = argparse.ArgumentParser(description="Profile local LLM inference on NVIDIA GPUs")
    parser.add_argument('-w', '--watch', action='store_true', help='refresh live stats until Ctrl-C')
    parser.add_argument('-n','--interval',type=float, default = 1.0, metavar='SECONDS', help='refresh live stats in watch mode (default: 1.0)')

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error('interval must be > 0')

    nv.nvmlInit()
    try:
        h = nv.nvmlDeviceGetHandleByIndex(0)
        static = gpu_static(h)
        if args.watch:
            try:
                while True:
                    props = collect(h)
                    print("\033[H\033[2J", end="")
                    render(static, props)
                    time.sleep(args.interval)
            except KeyboardInterrupt:
                print()
                return
        else:
            render(static, collect(h))

    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    main()
