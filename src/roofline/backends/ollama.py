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
