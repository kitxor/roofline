import argparse
import time
from collections import deque

from rich.console import Console
from rich.live import Live

from roofline import gpu, render, collect, bench
from roofline.backends import ollama

console = Console(highlight=False)


def main():
    history = {"gpu": deque(maxlen=30), "mem_bus_util": deque(maxlen=30)}
    parser = argparse.ArgumentParser(description="Profile local LLM inference on NVIDIA GPUs")
    parser.add_argument('-w', '--watch', action='store_true', help='refresh live stats until Ctrl-C')
    parser.add_argument('-n', '--interval', type=float, default=1.0, metavar='SECONDS',
                        help='refresh live stats in watch mode (default: 1.0)')
    sub = parser.add_subparsers(dest="command")
    bench_p = sub.add_parser("bench", help="measure TTFT, prefill and decode speed")
    bench_p.add_argument("model", help="Ollama model name, e.g. qwen2.5:7b")
    bench_p.add_argument("-r", "--runs", type=int, default=3, metavar="N",
                         help="measured runs after warm-up (default: 3)")

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error('interval must be > 0')
    if args.command == "bench" and args.runs < 1:
        parser.error('runs must be >= 1')

    gpu.init()
    try:
        h = gpu.handle()
        static = gpu.static(h)

        if args.command == "bench":
            loaded = ollama.models()
            if loaded:
                others = [elem["name"] for elem in loaded if elem["name"] != args.model]
                if others:
                    console.print(f"[dim]note: also loaded, sharing the GPU: {', '.join(others)}[/]")
            with console.status(f"Benchmarking {args.model}...") as status:
                result = bench.run(ollama, args.model, args.runs, progress=lambda msg: status.update(f"Benchmarking {args.model}: {msg}"))
            if result is None:
                console.print("Ollama is not running.")
                return 1
            elif 'error' in result:
                console.print(result.get("error"))
                return 1
            else:
                console.print(render.bench_panel(args.model, result, static["bandwidth"]))

        elif args.watch:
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
