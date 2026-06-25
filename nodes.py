import torch


def _pick_device():
    """First CUDA device whose compute capability the cu126 wheels can target (<= sm_90).

    A host may expose a newer GPU (e.g. Blackwell sm_120) that the cu126 build has no
    kernels for; selecting a supported device keeps the sealed worker portable.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("SealedCuda requires a CUDA GPU")
    for i in range(torch.cuda.device_count()):
        if torch.cuda.get_device_capability(i) <= (9, 0):
            return torch.device(f"cuda:{i}")
    return torch.device("cuda:0")


def _to_bhwc(image, device):
    """Coerce a ComfyUI IMAGE (torch tensor or numpy) to a (B,H,W,C) float32 tensor on device."""
    if not torch.is_tensor(image):
        image = torch.as_tensor(image)
    if image.dim() == 3:
        image = image.unsqueeze(0)
    return image.to(device=device, dtype=torch.float32)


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

        device = _pick_device()
        x = _to_bhwc(image, device)
        torch.manual_seed(seed)
        proj_in = torch.nn.Linear(x.shape[-1], embed_dim).to(device)
        attn = natten.NeighborhoodAttention2D(
            embed_dim=embed_dim, num_heads=num_heads, kernel_size=kernel_size
        ).to(device)
        proj_out = torch.nn.Linear(embed_dim, x.shape[-1]).to(device)
        with torch.no_grad():
            delta = proj_out(attn(proj_in(x)))
            y = (x + strength * delta).clamp(0.0, 1.0)
        # Sealed workers return numpy at the wire boundary; the host rebuilds the IMAGE tensor.
        return (y.cpu().numpy(),)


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

        device = _pick_device()
        a = _to_bhwc(image_a, device).permute(0, 3, 1, 2).contiguous()
        b = _to_bhwc(image_b, device).permute(0, 3, 1, 2).contiguous()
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
