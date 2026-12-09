import math
import torch
import torch.nn.functional as F

def tiny_unet_forward(x: torch.Tensor, timesteps: torch.Tensor, params: dict, num_groups: int) -> torch.Tensor:
    """
    Returns the network output of shape (B, C_out, H, W) with the dtype of x.
    """
    def res_block(h: torch.Tensor, e: torch.Tensor, prefix: str) -> torch.Tensor:
        out = F.group_norm(h, num_groups, params[f"{prefix}_norm1_weight"], params[f"{prefix}_norm1_bias"])
        out = F.conv2d(F.silu(out), params[f"{prefix}_conv1_weight"], params[f"{prefix}_conv1_bias"], stride=1, padding=1)

        proj = F.linear(F.silu(e), params[f"{prefix}_time_weight"], params[f"{prefix}_time_bias"])
        out = out + proj[:, :, None, None]

        out = F.group_norm(out, num_groups, params[f"{prefix}_norm2_weight"], params[f"{prefix}_norm2_bias"])
        out = F.conv2d(F.silu(out), params[f"{prefix}_conv2_weight"], params[f"{prefix}_conv2_bias"], stride=1, padding=1)

        if f"{prefix}_skip_weight" in params:
            skip = F.conv2d(h, params[f"{prefix}_skip_weight"], params[f"{prefix}_skip_bias"])
        else:
            skip = h
        return out + skip

    w_dtype = params["time_linear1_weight"].dtype
    E = params['time_linear1_weight'].shape[1]
    half = E // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=x.dtype) / half)
    args = timesteps.to(x.dtype)[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    e = F.linear(emb, params["time_linear1_weight"], params["time_linear1_bias"])
    e = F.linear(F.silu(e), params["time_linear2_weight"], params["time_linear2_bias"])

    h0 = F.conv2d(x, params["conv_in_weight"], params["conv_in_bias"], stride=1, padding=1)
    h1 = res_block(h0, e, "down_res")

    d = F.conv2d(h1, params["downsample_weight"], params["downsample_bias"], stride=2, padding=1)
    m = res_block(d, e, "mid_res")
    u = F.interpolate(m, scale_factor=2, mode="nearest")
    u = F.conv2d(u, params["upsample_weight"], params["upsample_bias"], stride=1, padding=1)

    cat = torch.cat([u, h1], dim=1)
    r_up = res_block(cat, e, "up_res")
    out = F.group_norm(r_up, num_groups, params["out_norm_weight"], params["out_norm_bias"])
    out = F.conv2d(F.silu(out), params["conv_out_weight"], params["conv_out_bias"], stride=1, padding=1)

    return out