from pathlib import Path

import requests

OLLAMA_HOST = "http://localhost:11434"


def models(host=OLLAMA_HOST):
    # returns loaded models
    try:
        res = requests.get(f"{host}/api/ps", timeout=2)
        _models = res.json()["models"]
        return _models
    except (OSError, ValueError, KeyError):
        return None


def metadata(name, host=OLLAMA_HOST):
    # returns static facts about a downloaded model; doesn't matter if it's loaded or not
    try:
        res = requests.post(f"{host}/api/show", json={"model": name}, timeout=2)
        res_json = res.json()
        return res_json
    except (OSError, ValueError):
        return None

def gguf_path(model_meta):
    # returns the path to the GGUF file
    # sample path: FROM /usr/share/ollama/.ollama/models/blobs/sha256-2bada8a7…
    if model_meta:
        response_list = model_meta.get("modelfile", "").splitlines()
        for line in response_list:
            if line.startswith("FROM /"):
                tok = line[5:].strip()
                return tok
    return None

def weight_bytes(model):
    path = gguf_path(metadata(model))
    if path is None:
        return None
    try:
        gguf_size = Path(path).stat().st_size
        return gguf_size
    except (OSError):
        return None

def generate(model, prompt, host=OLLAMA_HOST):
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
            # convert the numbers before sending to caller
            load_duration_s = res_json.get("load_duration", 0)/1e9
            prompt_eval_duration_s = res_json.get("prompt_eval_duration", 0)/1e9
            eval_duration_s = res_json.get("eval_duration", 0)/1e9

            return {"load_duration_s": load_duration_s,
                    "prompt_eval_count": res_json.get("prompt_eval_count", 0),
                    "prompt_eval_duration_s": prompt_eval_duration_s,
                    "eval_count": res_json.get("eval_count", 0),
                    "eval_duration_s": eval_duration_s,
                    "prompt_eval_cached_count": res_json.get("prompt_eval_cached_count", 0), }
    except (OSError, ValueError):
        return None
