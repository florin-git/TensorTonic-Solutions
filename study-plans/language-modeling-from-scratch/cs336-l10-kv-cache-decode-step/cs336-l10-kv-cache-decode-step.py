import torch
import math

def kv_cache_decode_step(
    query: torch.Tensor, new_key: torch.Tensor, new_value: torch.Tensor,
    key_cache: torch.Tensor, value_cache: torch.Tensor,
    num_query_heads: int, num_kv_heads: int,
) -> dict:
    """
    Returns a dict of tensors: output, new_key_cache, new_value_cache.
    """
    batch, query_heads, d = query.shape
    kv_heads = new_key.shape[1]
    group = query_heads // kv_heads

    # (b, kv_heads, g, 1, d)
    grouped_query = query.reshape(batch, kv_heads, group, d).unsqueeze(-2)

    # (b, kv_heads, seq, d)
    key_cache = torch.cat([key_cache, new_key.unsqueeze(-2)], dim=-2)

    scores = torch.einsum("bhgsd,bhtd->bhgst", grouped_query, key_cache) / math.sqrt(d)
    probs = torch.softmax(scores, -1)

    value_cache = torch.cat([value_cache, new_value.unsqueeze(-2)], dim=-2)
    out = torch.einsum("bhgst,bhtd->bhgsd", probs, value_cache)
    # out = probs @ value_cache
    return {
        "output": out.reshape(batch, query_heads, d),
        "new_key_cache": key_cache,
        "new_value_cache": value_cache
    } 
