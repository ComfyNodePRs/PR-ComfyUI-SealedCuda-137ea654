import torch


def _to_bhwc_cuda(image):
    """Coerce a ComfyUI IMAGE (torch tensor or numpy) to a (B,H,W,C) float32 CUDA tensor."""
    if not torch.is_tensor(image):
        image = torch.as_tensor(image)
    if image.dim() == 3:
        image = image.unsqueeze(0)
    return image.to(device="cuda", dtype=torch.float32)


class SealedNATTEN:
    """Neighborhood-attention image filter running in the sealed worker's own CUDA torch."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "embed_dim": ("INT", {"default": 32, "min": 8, "max": 256, "step": 8}),
                "num_heads": ("INT", {"default": 1, "min": 1, "max": 16}),
                "kernel_size": ("INT", {"default": 7, "min": 3, "max": 31, "step": 2}),
                "strength": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 4.0, "step": 0.05}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "sealedcuda"

    def run(self, image, embed_dim, num_heads, kernel_size, strength, seed):
        import natten

        x = _to_bhwc_cuda(image)
        torch.manual_seed(seed)
        proj_in = torch.nn.Linear(x.shape[-1], embed_dim).cuda()
        attn = natten.NeighborhoodAttention2D(
            embed_dim=embed_dim, num_heads=num_heads, kernel_size=kernel_size
        ).cuda()
        proj_out = torch.nn.Linear(embed_dim, x.shape[-1]).cuda()
        with torch.no_grad():
            delta = proj_out(attn(proj_in(x)))
            y = (x + strength * delta).clamp(0.0, 1.0)
        return (y.cpu(),)


class SealedFusedSSIM:
    """Structural-similarity metric between two images via the fused-ssim CUDA kernel."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image_a": ("IMAGE",),
                "image_b": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("FLOAT",)
    RETURN_NAMES = ("ssim",)
    FUNCTION = "run"
    CATEGORY = "sealedcuda"

    def run(self, image_a, image_b):
        import fused_ssim

        a = _to_bhwc_cuda(image_a).permute(0, 3, 1, 2).contiguous()
        b = _to_bhwc_cuda(image_b).permute(0, 3, 1, 2).contiguous()
        with torch.no_grad():
            value = fused_ssim.fused_ssim(a, b, train=False)
        return (float(value),)


NODE_CLASS_MAPPINGS = {
    "SealedNATTEN": SealedNATTEN,
    "SealedFusedSSIM": SealedFusedSSIM,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SealedNATTEN": "Sealed NATTEN Filter (CUDA)",
    "SealedFusedSSIM": "Sealed Fused-SSIM (CUDA)",
}
