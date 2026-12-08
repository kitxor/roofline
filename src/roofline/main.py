import pynvml as nv

def main():

    nv.nvmlInit()
    try:
        h = nv.nvmlDeviceGetHandleByIndex(0)

        name  = nv.nvmlDeviceGetName(h)
        temp  = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
        power = nv.nvmlDeviceGetPowerUsage(h) / 1000          # mW → W
        limit = nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000
        mem   = nv.nvmlDeviceGetMemoryInfo(h)
        util  = nv.nvmlDeviceGetUtilizationRates(h)


        bus  = nv.nvmlDeviceGetMemoryBusWidth(h)               # bits
        mclk = nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM)  # MHz
        bw   = bus / 8 * mclk * 1e6 * 2 / 1e9                  # GB/s

        print(f"name: {name} | temp: {temp} degree celsius | power: {power}/limit: {limit} W")
        print(f"VRAM: {mem.used/2**30}/{mem.total/2**30} GB | GPU: {util.gpu}% | mem-bus: {util.memory}%")
        print(f"Bandwidth ceiling: {bw} GB/s")


        procs = nv.nvmlDeviceGetComputeRunningProcesses(h) + nv.nvmlDeviceGetGraphicsRunningProcesses(h)

        for p in procs:
            pname =  open(f"/proc/{p.pid}/comm").read().strip()
            print(f"{pname} pid: {p.pid} {(p.usedGpuMemory or 0)/2**20} MiB")

    finally:
        nv.nvmlShutdown()

if __name__ == "__main__":
    main()
