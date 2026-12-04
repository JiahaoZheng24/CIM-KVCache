import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"

# Linear layers that live on CIM tiles (attention + MLP projections)
# lm_head and embed_tokens are excluded — they stay in digital memory
CIM_LINEAR_NAMES = {"q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"}

# Cached models
_model_8bit = None      # BitsAndBytes 8-bit — for 8-bit ideal baseline
_model_fp16 = None      # FP16 — for CIM noise injection
_tokenizer = None


def load_tokenizer(model_id: str = None):
    global _tokenizer
    mid = model_id or MODEL_ID
    if _tokenizer is None or getattr(_tokenizer, "_loaded_for", None) != mid:
        _tokenizer = AutoTokenizer.from_pretrained(mid)
        _tokenizer._loaded_for = mid
    return _tokenizer


def load_8bit_model():
    """
    Load model quantized to 8-bit via BitsAndBytes.
    Used as the 8-bit ideal baseline (digital quantization, no CIM noise).
    """
    global _model_8bit
    if _model_8bit is None:
        _model_8bit = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=BitsAndBytesConfig(load_in_8bit=True),
            device_map="auto"
        )
        _model_8bit.eval()
    return _model_8bit, load_tokenizer()


def release_8bit_model():
    """Release the cached 8-bit model to free GPU memory."""
    global _model_8bit
    _model_8bit = None


def load_fp16_model(model_id: str = None):
    """Load model in FP16. Used as the base for CIM noise injection."""
    global _model_fp16
    mid = model_id or MODEL_ID
    if _model_fp16 is None or getattr(_model_fp16, "_loaded_for", None) != mid:
        _model_fp16 = AutoModelForCausalLM.from_pretrained(
            mid,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        _model_fp16.eval()
        _model_fp16._loaded_for = mid
    return _model_fp16, load_tokenizer(mid)


def release_fp16_model():
    """Release the cached FP16 model to free GPU memory before loading another."""
    global _model_fp16, _tokenizer
    _model_fp16 = None
    _tokenizer = None
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class CIMWeightHook:
    """
    Single hook merging DAC input quantization, weight noise, and ADC output
    quantization into one forward call. Original module.weight is never modified.

    Execution order per forward call:
      1. Quantize input activations (DAC) — if input_bound is provided
      2. F.linear with quantized_weight + noise
      3. Quantize output activations (ADC) — if output_bound is provided
    """

    @staticmethod
    def _mse_optimal_bound(w: torch.Tensor, n_search: int = 50) -> torch.Tensor:
        """
        Per-output-channel MSE-optimal clipping.
        Searches for the clip bound α (as a fraction of per-channel max) that
        minimizes quantization MSE against the original weights.
        w: [out_features, in_features] float32
        Returns bound: [out_features, 1]
        """
        w_max = w.abs().max(dim=1, keepdim=True).values.clamp(min=1e-8)
        best_bound = w_max.clone()
        best_mse = torch.full_like(w_max, float('inf'))
        for i in range(n_search):
            alpha = 0.5 + 0.5 * i / (n_search - 1)  # sweep 50% → 100% of max
            bound = w_max * alpha
            scale = bound / 127.5
            w_q = torch.round(torch.clamp(w, -bound, bound) / scale) * scale
            mse = ((w - w_q) ** 2).mean(dim=1, keepdim=True)
            improve = mse < best_mse
            best_bound = torch.where(improve, bound, best_bound)
            best_mse = torch.where(improve, mse, best_mse)
        return best_bound

    @staticmethod
    def _std_bound(w: torch.Tensor, alpha: float = 3.5) -> torch.Tensor:
        """
        Per-output-channel std-based clipping (Analog Foundation Models, Eq. 4).
        bound = α · std(W_{:,i}), clamped to not exceed per-channel max.
        w: [out_features, in_features] float32
        Returns bound: [out_features, 1]
        """
        w_max = w.abs().max(dim=1, keepdim=True).values.clamp(min=1e-8)
        bound = alpha * w.std(dim=1, keepdim=True)
        return torch.minimum(bound.clamp(min=1e-8), w_max)

    def __init__(self, module: nn.Linear, w_noise: float,
                 input_bound: float = None, output_bound: float = None,
                 w_clip: str = "mse", input_bits: int = 8):
        """
        w_clip: clipping method for per-channel weight quantization.
          "mse" — MSE-optimal (grid search, default)
          "std" — α·std per channel (Analog Foundation Models Eq. 4, α=3.5)
          "max" — no clipping, use per-channel max abs
        input_bits: bit-width of the input (DAC) activation quantization.
        """
        self.input_bits = input_bits
        w = module.weight.data.float()
        if w_clip == "std":
            bound = self._std_bound(w, alpha=3.5)
        elif w_clip == "max":
            bound = w.abs().max(dim=1, keepdim=True).values.clamp(min=1e-8)
        else:  # "mse"
            bound = self._mse_optimal_bound(w)
        w_clipped = torch.clamp(w, -bound, bound)
        scale = bound / 127.5
        quantized = torch.round(w_clipped / scale) * scale            # fp32
        if w_noise > 0.0:
            # Programming noise: std = w_noise × per-channel std(W), NOT × range.
            # Per-channel max is dominated by a few outlier weights (max ≈ 3-5·std
            # for ~Gaussian columns), so scaling noise by the range over-injects
            # by that factor on every channel. Using std matches the device-noise
            # convention in "Analog Foundation Models" and keeps σ physically sane.
            w_std = w.std(dim=1, keepdim=True).clamp(min=1e-8)
            quantized = quantized + torch.randn_like(w) * (w_noise * w_std)
        # Replace module.weight in-place with the merged noisy quantized tensor
        # and stash the original on CPU for restore in remove().
        # This avoids holding 2× weight-sized tensors per layer in GPU memory.
        self._module = module
        self._orig_weight_cpu = module.weight.data.detach().cpu().clone()
        module.weight.data = quantized.to(module.weight.dtype)
        del w, w_clipped, quantized
        dev = module.weight.device
        dtype = module.weight.dtype
        if isinstance(input_bound, torch.Tensor):
            self.input_bound = input_bound.to(device=dev, dtype=dtype)
        else:
            self.input_bound = input_bound  # float scalar or None
        if isinstance(output_bound, torch.Tensor):
            self.output_bound = output_bound.to(device=dev, dtype=dtype)
        else:
            self.output_bound = output_bound
        self._handle = module.register_forward_hook(self._hook_fn)

    @staticmethod
    def _quantize(x: torch.Tensor, bound, n_bit: int = 8) -> torch.Tensor:
        """n-bit symmetric quantization; bound can be a scalar or per-channel tensor.

        Internal arithmetic is done in fp32: at n_bit >= 14 the integer grid
        (|x/scale| up to 2^(n-1)) exceeds fp16's exact-integer range (2048),
        so doing the round in fp16 silently caps effective precision at ~12-bit.
        Cast to fp32 for the round and cast back to the input dtype at the end.
        """
        qmax = 2 ** (n_bit - 1) - 0.5            # 127.5 for 8-bit
        in_dtype = x.dtype
        x32 = x.float()
        b32 = bound.float() if torch.is_tensor(bound) else float(bound)
        scale = b32 / qmax
        x32 = torch.minimum(torch.maximum(x32, -b32), b32)
        return (torch.round(x32 / scale) * scale).to(in_dtype)

    def _hook_fn(self, module, input, output):
        x = input[0]
        if self.input_bound is not None:
            x = self._quantize(x, self.input_bound, self.input_bits)
        result = F.linear(x, module.weight, module.bias)
        if self.output_bound is not None:
            result = self._quantize(result, self.output_bound)   # ADC stays 8-bit
        return result

    def remove(self):
        self._handle.remove()
        # Restore the original fp16 weight from CPU shadow
        self._module.weight.data = self._orig_weight_cpu.to(
            device=self._module.weight.device, dtype=self._module.weight.dtype
        )
        self._orig_weight_cpu = None


def apply_cim_weight_hooks(model, w_noise: float,
                           input_bounds: dict = None, output_bounds: dict = None,
                           w_clip: str = "mse", od_input_bits: int = 8):
    """
    Register CIMWeightHook on all CIM linear layers.
    input_bounds / output_bounds: dicts of layer_full_name -> bound from calibration.
    w_clip: "mse" | "std" | "max"  — weight clipping method passed to CIMWeightHook.
    od_input_bits: input (DAC) bit-width for o_proj / down_proj. Their inputs
      carry large outliers, so they can be modeled with a higher-precision DAC
      than the 8-bit used for the other (norm-preceded) layers.
    Returns list of hooks — call hook.remove() on each to restore original forward.
    """
    hooks = []
    count = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name.split(".")[-1] in CIM_LINEAR_NAMES:
            layer = name.split(".")[-1]
            ib = input_bounds.get(name) if input_bounds else None
            ob = output_bounds.get(name) if output_bounds else None
            bits = od_input_bits if layer in ("o_proj", "down_proj") else 8
            hooks.append(CIMWeightHook(module, w_noise, input_bound=ib, output_bound=ob,
                                       w_clip=w_clip, input_bits=bits))
            count += 1
    print(f"Registered CIM weight hooks on {count} layers "
          f"(w_noise={w_noise*100:.1f}%, o/down input={od_input_bits}-bit)")
    return hooks


def remove_cim_weight_hooks(hooks):
    for h in hooks:
        h.remove()
    print(f"Removed {len(hooks)} CIM weight hooks")
