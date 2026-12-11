import torch
import math

def causal_gqa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    Returns the attention tensor with the same shape and dtype as q.
    """
    batch, query_heads, seq_len, d = q.shape
    kv_heads = k.shape[1]
    group_size = query_heads // kv_heads

    grouped_q = q.reshape(batch, kv_heads, group_size, seq_len, d)

    # The G axis exists only on the query side, 
    # so K/V get broadcast across it and never get copied.
    attention_scores = torch.einsum("bhgsd,bhtd->bhgst", grouped_q, k) / math.sqrt(d)

    mask = causal_mask(seq_len).to(q.device)
    attention_scores = attention_scores.masked_fill_(mask, float("-inf"))
    probs = torch.softmax(attention_scores, dim=-1)
    out = torch.einsum("bhgst,bhtd->bhgsd", probs, v)
    return out.reshape(batch, query_heads, seq_len, d)


def causal_mask(size: int) -> torch.Tensor:
    return torch.triu(torch.ones(1, size, size), diagonal=1).type(torch.bool)
    # return mask == 0
    
    
