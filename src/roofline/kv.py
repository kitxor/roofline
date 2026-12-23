
# q8_0 : 32 values @ 8 bits each -> 32 bytes + 2 bytes for scale = 34 bytes
# q4_0 : 32 values @ 4 bits each -> 16 bytes + 2 bytes for scale = 18 bytes
# f16 : no blocks no scale only 2 bytes per value
KV_BYTES = {"f16": 2, "q8_0": 34 / 32, "q4_0": 18 / 32}  # --bytes per stored value by --cache type
def dims(model_meta):
    if not model_meta:
        return None
    info = model_meta.get("model_info", {})
    arch = info.get("general.architecture")
    if arch is None:
        return None
    block_count = info.get(f"{arch}.block_count")
    attn_head_count = info.get(f"{arch}.attention.head_count")
    attn_head_count_kv = info.get(f"{arch}.attention.head_count_kv")
    embedding_length = info.get(f"{arch}.embedding_length")
    if None in (block_count, attn_head_count, attn_head_count_kv, embedding_length):
        return None
    key_len = info.get(f"{arch}.attention.key_length") or (embedding_length // attn_head_count)
    value_len = info.get(f"{arch}.attention.value_length") or (embedding_length // attn_head_count)
    interval = info.get(f"{arch}.full_attention_interval")
    if interval:
        layers = block_count // interval
    else:
        layers = block_count
    return {"layers": layers, "kv_heads": attn_head_count_kv, "key_len": key_len, "value_len": value_len}


def cache_bytes(model_dims, runner):
    if None in (model_dims, runner):
        return None
    if runner['ctx']:
        ctx = int(runner['ctx'])
    else:
        return None
    bytes_k = KV_BYTES.get(runner["cache_k"] or "f16")
    bytes_v = KV_BYTES.get(runner["cache_v"] or "f16")
    if None in (bytes_v, bytes_k):
        return None
    # {"layers": layers, "kv_heads": attn_head_count_kv, "key_len": key_len, "value_len": value_len}

    per_token = model_dims["layers"] * model_dims["kv_heads"] * (model_dims["key_len"] * bytes_k + model_dims["value_len"] * bytes_v)
    return ctx * per_token
