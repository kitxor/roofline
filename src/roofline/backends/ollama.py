from pathlib import Path

import requests

OLLAMA_HOST = "http://localhost:11434"


def models(host=OLLAMA_HOST):
    try:
        res = requests.get(f"{host}/api/ps", timeout=2)
        _models = res.json()["models"]
        return _models
    except (OSError, ValueError, KeyError):
        return None


def show(name, host=OLLAMA_HOST):
    try:
        res = requests.post(f"{host}/api/show", json={"model": name}, timeout=2)
        res_json = res.json()
        return res_json
    except (OSError, ValueError):
        return None


def blob(model_meta):
    if model_meta:
        response_list = model_meta.get("modelfile", "").splitlines()
        for line in response_list:
            if line.startswith("FROM /"):
                tok = line[5:].strip()
                return tok
    else:
        return None
def weight_bytes(model):
    path = blob(show(model))
    if path is None:
        return None
    try:
        gguf_size = Path(path).stat().st_size
        return gguf_size
    except (OSError):
        return None

def bench(model, prompt, host=OLLAMA_HOST):
    try:
        # num_predict : keeping output length fixed
        # temperature : keeping it 0 ; gives the same output every time
        res = requests.post(f"{host}/api/generate", json={
            "model": model, "prompt": prompt, "stream": False, "options": {"num_predict": 200, "temperature": 0}},
                            timeout=300)
        res_json = res.json()
        if 'error' in res_json:
            return {"error": res_json['error']}
        else:
            # load_duration, prompt_eval_count, prompt_eval_duration,
            # eval_count, eval_duration, prompt_eval_cached_count
            return {"load_duration": res_json.get("load_duration"),
                    "prompt_eval_count": res_json.get("prompt_eval_count"),
                    "prompt_eval_duration": res_json.get("prompt_eval_duration"),
                    "eval_count": res_json.get("eval_count"),
                    "eval_duration": res_json.get("eval_duration"),
                    "prompt_eval_cached_count": res_json.get("prompt_eval_cached_count", 0), }
    except (OSError, ValueError):
        return None
