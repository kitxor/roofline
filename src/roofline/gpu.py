import pynvml as nv


def init():
    nv.nvmlInit()


def shutdown():
    nv.nvmlShutdown()


def handle():
    h = nv.nvmlDeviceGetHandleByIndex(0)
    return h


def static(h):
    name = nv.nvmlDeviceGetName(h)
    limit = nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000
    bus = nv.nvmlDeviceGetMemoryBusWidth(h)  # bits
    mclk = nv.nvmlDeviceGetMaxClockInfo(h, nv.NVML_CLOCK_MEM)  # MHz
    bw = bus / 8 * mclk * 1e6 * 2 / 1e9  # GB/s
    props = {"name": name, "limit": limit, "bandwidth": bw}
    return props


def dynamic(h):
    temp = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
    power = nv.nvmlDeviceGetPowerUsage(h) / 1000  # mW -> W
    mem = nv.nvmlDeviceGetMemoryInfo(h)
    util = nv.nvmlDeviceGetUtilizationRates(h)
    # store GPU props here.
    return {"temp": temp, "power": power, "mem_used": mem.used,
            "mem_total": mem.total, "gpu_util": util.gpu, "mem_bus_util": util.memory}


def procs(h):
    procs = nv.nvmlDeviceGetComputeRunningProcesses(h) + nv.nvmlDeviceGetGraphicsRunningProcesses(h)
    return procs
