import torch

def topk_moe_router(x: torch.Tensor, w_router: torch.Tensor, expert_outputs: torch.Tensor, shared_output: torch.Tensor, k: int) -> dict:
    """
    Returns tensors in a dict: output, selected_experts, selected_weights, token_fraction, probability_mass.
    """
    # score for every expert, shape (T, E)
    scores = x @ w_router
    selected_experts = torch.argsort(
        scores, dim=-1, descending=True, stable=True
    )[:, :k]
    selected_scores = torch.gather(scores, dim=1, index=selected_experts)
    selected_weights = torch.softmax(selected_scores, dim=-1)
    
    output_width = expert_outputs.shape[-1]
    expanded_indices = selected_experts.unsqueeze(-1).expand(-1, -1, output_width)
    selected_outputs = torch.gather(expert_outputs, 1, expanded_indices)
    routed = (selected_outputs * selected_weights.unsqueeze(-1)).sum(1)

    selection_mask = torch.zeros(
        x.shape[0], w_router.shape[1], dtype=torch.bool, device=x.device
    )
    selection_mask.scatter_(1, selected_experts, True)
    token_fraction = selection_mask.float().mean(dim=0)
    probability_mass = torch.softmax(scores, dim=-1).mean(dim=0)

    return {
        "output": (shared_output.float() + routed).to(x.dtype),
        "selected_experts": selected_experts,
        "selected_weights": selected_weights.to(x.dtype),
        "token_fraction": token_fraction.to(x.dtype),
        "probability_mass": probability_mass.to(x.dtype)
    }



    
