import torch
import torch.nn.functional as F

def time_residual_block(x: torch.Tensor, time_embedding: torch.Tensor, params: dict, num_groups: int) -> torch.Tensor:
    """
    Returns the block output of shape (B, C_out, H, W) with the dtype of x.
    """
    B, C_in, H, W = x.shape
    tau = F.linear(F.silu(time_embedding), params['time_weight'], params['time_bias'])
    gn1 = F.group_norm(x, num_groups, params['norm1_weight'], params['norm1_bias'])
    h = F.conv2d(F.silu(gn1), params['conv1_weight'], bias=params['conv1_bias'], stride=1, padding=1) + tau[:, :, None, None]
    gn2 = F.group_norm(h, num_groups, params['norm2_weight'], params['norm2_bias'])
    h = F.conv2d(F.silu(gn2), params['conv2_weight'], bias=params['conv2_bias'], stride=1, padding=1)
    if 'skip_weight' in params:
        skip = F.conv2d(x, params['skip_weight'], bias=params['skip_bias'])
    else:
        skip = x

    return skip + h
