import pynvml as nv
import requests
from pathlib import Path


OLLAMA_HOST = "http://localhost:11434"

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


def render(snap):
    name = snap.get("name")
    temp = snap.get("temp")
    power = snap.get("power")
    limit = snap.get("limit")
    mem_used = snap.get("mem_used")


    print(f"name: {name} | temp: {temp} degree celsius | power: {power:.0f}/limit: {limit:.0f} W")
    print(f"VRAM: {mem.used/2**30:.1f}/{mem.total/2**30:.1f} GiB ({mem.used/mem.total:.0%}) | GPU: {util.gpu}% | mem-bus: {util.memory}%")
    print(f"Bandwidth ceiling: {bw:.0f} GB/s")

    # store GPU props here. 
    props["gpu"] = {"name": name, "temp": temp, "power": power, "limit": limit, "mem_used": mem.used, 
                    "mem_total": mem.total, "gpu_util": util.gpu, "mem_bus_util": util.memory , "bandwidth": bw}



def collect():
    props = {}
    list_ollama_models = ollama_models() or []

    blob_to_model = {}
    for m in list_ollama_models:
        model_blob_name = model_blob(m["name"])
        if model_blob_name:
            blob_to_model[model_blob_name] = m["name"]
    
    nv.nvmlInit()
    try:
        h = nv.nvmlDeviceGetHandleByIndex(0)

        name  = nv.nvmlDeviceGetName(h)
        temp  = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
        power = nv.nvmlDeviceGetPowerUsage(h) / 1000 # mW -> W
        limit = nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000
        mem   = nv.nvmlDeviceGetMemoryInfo(h)
        util  = nv.nvmlDeviceGetUtilizationRates(h)
        bus  = nv.nvmlDeviceGetMemoryBusWidth(h) # bits
        mclk = nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM)  # MHz
        bw   = bus / 8 * mclk * 1e6 * 2 / 1e9        # GB/s

        # store GPU props here. 
        props["gpu"] = {"name": name, "temp": temp, "power": power, "limit": limit, "mem_used": mem.used, 
                        "mem_total": mem.total, "gpu_util": util.gpu, "mem_bus_util": util.memory , "bandwidth": bw}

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


    finally:
        nv.nvmlShutdown()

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
    props = {}
    list_ollama_models = ollama_models() or []

    blob_to_model = {}
    for m in list_ollama_models:
        model_blob_name = model_blob(m["name"])
        if model_blob_name:
            blob_to_model[model_blob_name] = m["name"]
    
    nv.nvmlInit()
    try:
        h = nv.nvmlDeviceGetHandleByIndex(0)

        name  = nv.nvmlDeviceGetName(h)
        temp  = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
        power = nv.nvmlDeviceGetPowerUsage(h) / 1000 # mW -> W
        limit = nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000
        mem   = nv.nvmlDeviceGetMemoryInfo(h)
        util  = nv.nvmlDeviceGetUtilizationRates(h)


        bus  = nv.nvmlDeviceGetMemoryBusWidth(h) # bits
        mclk = nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM)  # MHz
        bw   = bus / 8 * mclk * 1e6 * 2 / 1e9        # GB/s

        print(f"name: {name} | temp: {temp} degree celsius | power: {power:.0f}/limit: {limit:.0f} W")
        print(f"VRAM: {mem.used/2**30:.1f}/{mem.total/2**30:.1f} GiB ({mem.used/mem.total:.0%}) | GPU: {util.gpu}% | mem-bus: {util.memory}%")
        print(f"Bandwidth ceiling: {bw:.0f} GB/s")

        # store GPU props here. 
        props["gpu"] = {"name": name, "temp": temp, "power": power, "limit": limit, "mem_used": mem.used, 
                        "mem_total": mem.total, "gpu_util": util.gpu, "mem_bus_util": util.memory , "bandwidth": bw}


        procs = nv.nvmlDeviceGetComputeRunningProcesses(h) + nv.nvmlDeviceGetGraphicsRunningProcesses(h)

        proc_details = []
        for p in procs:
            pname =  open(f"/proc/{p.pid}/comm").read().strip()

            model_label = None
            if pname == "llama-server":
                blob = runner_blob(p.pid)
                if blob:
                    model_label = blob_to_model.get(blob)

            if model_label:
                print(f"{pname} pid: {p.pid} | Model Label: {model_label} | used GPU Memory {(p.usedGpuMemory or 0)/2**20:.1f} MiB")
            else:
                print(f"{pname} pid: {p.pid} | used GPU Memory {(p.usedGpuMemory or 0)/2**20:.1f} MiB")

            proc_details.append({"pname": pname, "pid": p.pid, "model_label":model_label, "used_gpu_memory":p.usedGpuMemory})
        props["procs"] = proc_details


    finally:
        nv.nvmlShutdown()

    print("\n")

    model_details = []
    for m in list_ollama_models:
        name = m["name"]
        size = m["size"]
        param_size, vram, context_length = m["details"]["parameter_size"], m["size_vram"], m["context_length"]
        spill = size - vram
        print(f"{name} | {size/2**30:.1f} GiB | GPU {vram/size:.0%} | ctx: {context_length} | param size: {param_size}")
        if spill > 0:
            print(f"{spill/2**30:.1f} GiB spilled from GPU to CPU. Expect slow decode.")
        else:
            print(f"there is no spill")
        model_details.append({"name": name, "size": size, "param_size": param_size, "vram": vram, "context_length": context_length, "spill": spill})
    
    props["models"] = model_details

    return props

        



if __name__ == "__main__":
    props = main()
    print(props)
