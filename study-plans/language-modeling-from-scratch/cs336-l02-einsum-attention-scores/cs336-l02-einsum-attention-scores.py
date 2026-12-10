import torch

def attention_scores(q: torch.Tensor, k: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns scores of shape (batch, heads, query_length, key_length).
    """
    d_h = k.shape[-1] // num_heads
    # (batch, seq_len, d_model) -> (batch, seq_len, num_heads, d_h)
    q = q.view(q.shape[0], q.shape[1], num_heads, d_h)

    # (batch, seq_len, num_heads, d_h) -> (batch, num_heads, seq_len, d_h)
    q = q.transpose(1, 2)
    k = k.view(k.shape[0], k.shape[1], num_heads, d_h).transpose(1, 2)

    return torch.einsum("bhqd,bhkd->bhqk", q, k) / (d_h ** 0.5)
    
    
