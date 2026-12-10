import pynvml as nv
import requests


def ollama_models(host="http://localhost:11434"):
    try:
        res = requests.get(f"{host}/api/ps", timeout=2)
        models = res.json()["models"]
        return models
    except OSError:
        return None




def main():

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

        print(f"name: {name} | temp: {temp} degree celsius | power: {power}/limit: {limit} W")
        print(f"VRAM: {mem.used/2**30:.1f}/{mem.total/2**30:.1f} GiB ({mem.used/mem.total:.0%}) | GPU: {util.gpu}% | mem-bus: {util.memory}%")
        print(f"Bandwidth ceiling: {bw} GiB/s")


        procs = nv.nvmlDeviceGetComputeRunningProcesses(h) + nv.nvmlDeviceGetGraphicsRunningProcesses(h)

        for p in procs:
            pname =  open(f"/proc/{p.pid}/comm").read().strip()
            print(f"{pname} pid: {p.pid} | used GPU Memory {(p.usedGpuMemory or 0)/2**20:.1f} MiB")

    finally:
        nv.nvmlShutdown()

    print("\n")
    list_ollama_models = ollama_models() or []

    for m in list_ollama_models:
        name = m["name"]
        size = m["size"]
        param_size, vram, context_length = m["details"]["parameter_size"], m["size_vram"], m["context_length"]
        spill = size - vram
        print(f"{name} | {size/2**30:.1f} GiB | GPU {vram/size:.0%} | ctx: {context_length}")
        if spill > 0:
            print(f"{spill/2**30:.0%} GiB spilled from GPU to CPU. Expect slow decode.")
        else:
            print(f"there is no spill")



if __name__ == "__main__":
    main()
