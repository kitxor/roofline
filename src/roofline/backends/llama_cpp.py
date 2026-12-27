from pathlib import Path


def runner_args(pid):
    # tr '\0' ' ' < /proc/21399/cmdline; echo
    try:
        full_cmd = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []

    # args are separated by null bytes, it ends with null byte as well, so let's strip it before splitting it.
    arg_list = full_cmd.rstrip(b"\0").split(b"\0")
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
