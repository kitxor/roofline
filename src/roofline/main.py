import argparse
import time
from collections import deque

from rich.console import Console
from rich.live import Live

from roofline import gpu, render, collect

console = Console(highlight=False)


def main():
    history = {"gpu": deque(maxlen=30), "mem_bus_util": deque(maxlen=30)}
    parser = argparse.ArgumentParser(description="Profile local LLM inference on NVIDIA GPUs")
    parser.add_argument('-w', '--watch', action='store_true', help='refresh live stats until Ctrl-C')
    parser.add_argument('-n', '--interval', type=float, default=1.0, metavar='SECONDS',
                        help='refresh live stats in watch mode (default: 1.0)')

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error('interval must be > 0')

    gpu.init()
    try:
        h = gpu.handle()
        static = gpu.static(h)
        if args.watch:
            try:
                with Live(console=console, auto_refresh=False) as live:
                    while True:
                        props = collect.collect(h)
                        history["gpu"].append(props["gpu"]["gpu_util"])
                        history["mem_bus_util"].append(props["gpu"]["mem_bus_util"])
                        live.update(render.render(static, props, history), refresh=True)
                        time.sleep(args.interval)
            except KeyboardInterrupt:
                return
        else:
            console.print(render.render(static, collect.collect(h), history))
    finally:
        gpu.shutdown()


if __name__ == "__main__":
    main()
