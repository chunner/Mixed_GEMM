import accel_ip
import torch
from torch.autograd import Function
import torch.nn as nn
import numpy as np
from torch.profiler import profile, record_function, ProfilerActivity

MODE_FP16 = 0
MODE_INT8 = 1
MODE_INT4 = 2
MODE_FP32 = 3  # Python path keeps mode=3 as pass-through FP32.

# Performance-oriented defaults for model inference.
FPGA_VERBOSE = False
ENABLE_WEIGHT_PACK_CACHE = True

CPP_PACKERS_AVAILABLE = all(
    hasattr(accel_ip, name)
    for name in (
        "pack_int8_a",
        "pack_int8_bt",
        "pack_int4_a",
        "pack_int4_bt",
        "pack_fp16_a",
        "pack_fp16_bt",
    )
)

CPP_QUANT_PACKERS_AVAILABLE = all(
    hasattr(accel_ip, name)
    for name in (
        "quantize_pack_a",
        "quantize_pack_bt",
    )
)

CPP_TORCH_PTR_QUANT_PACKERS_AVAILABLE = all(
    hasattr(accel_ip, name)
    for name in (
        "quantize_pack_a_from_ptr",
        "quantize_pack_bt_from_ptr",
    )
)


# ================== Quantization Utilities ================== #
def quantize_tensor(tensor, mode):
    """
    Quantize a tensor for the selected accelerator mode.

    Mode mapping (aligned with Quant_distilBERT.py / performance_test.py):
      0 = FP16
      1 = INT8
      2 = INT4
      3 = FP32 pass-through (software-side fallback convention)

    Returns:
      (quantized_tensor, scale)
    """
    if mode == MODE_FP16:
        return tensor.half().contiguous(), 1.0
    if mode == MODE_INT8:
        abs_max = tensor.abs().max()
        scale = 1.0 if abs_max == 0 else (127.0 / abs_max)
        q_tensor = (tensor * scale).round().clamp(-128, 127).to(torch.int8)
        return q_tensor.contiguous(), scale
    if mode == MODE_INT4:
        abs_max = tensor.abs().max()
        scale = 1.0 if abs_max == 0 else (7.0 / abs_max)
        q_tensor = (tensor * scale).round().clamp(-8, 7).to(torch.int8)
        return q_tensor.contiguous(), scale
    if mode == MODE_FP32:
        return tensor.contiguous(), 1.0
    raise ValueError(f"Unsupported mode: {mode}")

def dequantize_tensor(tensor, scale, mode):
    """
    Dequantize the input tensor to FP32 based on the specified mode.
    """
    if mode in (MODE_INT8, MODE_INT4):
        return tensor.float() / scale
    return tensor.float()


def _pack_int8_a(a_int8: np.ndarray) -> np.ndarray:
    if CPP_PACKERS_AVAILABLE:
        return accel_ip.pack_int8_a(a_int8)
    m, k = a_int8.shape
    if k % 4 != 0:
        raise ValueError(f"INT8 mode requires k % 4 == 0, got k={k}")
    out = np.zeros((m * k + 3) // 4, dtype=np.uint32)
    idx = 0
    for i in range(m):
        for kw in range(k // 4):
            word = 0
            base = kw * 4
            for p in range(4):
                v = int(a_int8[i, base + p]) & 0xFF
                word |= v << (8 * p)
            out[idx] = np.uint32(word)
            idx += 1
    return out


def _pack_int8_bt(b_int8: np.ndarray) -> np.ndarray:
    if CPP_PACKERS_AVAILABLE:
        return accel_ip.pack_int8_bt(b_int8)
    k, n = b_int8.shape
    if k % 4 != 0:
        raise ValueError(f"INT8 mode requires k % 4 == 0, got k={k}")
    out = np.zeros((k * n + 3) // 4, dtype=np.uint32)
    idx = 0
    for j in range(n):
        for kw in range(k // 4):
            word = 0
            base = kw * 4
            for p in range(4):
                v = int(b_int8[base + p, j]) & 0xFF
                word |= v << (8 * p)
            out[idx] = np.uint32(word)
            idx += 1
    return out


def _pack_int4_a(a_int4: np.ndarray) -> np.ndarray:
    if CPP_PACKERS_AVAILABLE:
        return accel_ip.pack_int4_a(a_int4)
    m, k = a_int4.shape
    if k % 8 != 0:
        raise ValueError(f"INT4 mode requires k % 8 == 0, got k={k}")
    out = np.zeros((m * k + 7) // 8, dtype=np.uint32)
    idx = 0
    for i in range(m):
        for kw in range(k // 8):
            word = 0
            base = kw * 8
            for p in range(8):
                v = int(a_int4[i, base + p]) & 0xF
                word |= v << (4 * p)
            out[idx] = np.uint32(word)
            idx += 1
    return out


def _pack_int4_bt(b_int4: np.ndarray) -> np.ndarray:
    if CPP_PACKERS_AVAILABLE:
        return accel_ip.pack_int4_bt(b_int4)
    k, n = b_int4.shape
    if k % 8 != 0:
        raise ValueError(f"INT4 mode requires k % 8 == 0, got k={k}")
    out = np.zeros((k * n + 7) // 8, dtype=np.uint32)
    idx = 0
    for j in range(n):
        for kw in range(k // 8):
            word = 0
            base = kw * 8
            for p in range(8):
                v = int(b_int4[base + p, j]) & 0xF
                word |= v << (4 * p)
            out[idx] = np.uint32(word)
            idx += 1
    return out


def _pack_fp16_a(a_fp16: np.ndarray) -> np.ndarray:
    if CPP_PACKERS_AVAILABLE:
        return accel_ip.pack_fp16_a(a_fp16)
    m, k = a_fp16.shape
    if k % 2 != 0:
        raise ValueError(f"FP16 mode requires k % 2 == 0, got k={k}")
    out = np.zeros((m * k + 1) // 2, dtype=np.uint32)
    bits = a_fp16.view(np.uint16)
    idx = 0
    for i in range(m):
        for kw in range(k // 2):
            lo = int(bits[i, kw * 2])
            hi = int(bits[i, kw * 2 + 1])
            out[idx] = np.uint32(lo | (hi << 16))
            idx += 1
    return out


def _pack_fp16_bt(b_fp16: np.ndarray) -> np.ndarray:
    if CPP_PACKERS_AVAILABLE:
        return accel_ip.pack_fp16_bt(b_fp16)
    k, n = b_fp16.shape
    if k % 2 != 0:
        raise ValueError(f"FP16 mode requires k % 2 == 0, got k={k}")
    out = np.zeros((k * n + 1) // 2, dtype=np.uint32)
    bits = b_fp16.view(np.uint16)
    idx = 0
    for j in range(n):
        for kw in range(k // 2):
            lo = int(bits[kw * 2, j])
            hi = int(bits[kw * 2 + 1, j])
            out[idx] = np.uint32(lo | (hi << 16))
            idx += 1
    return out


def _to_numpy_contiguous(tensor: torch.Tensor, dtype):
    return np.ascontiguousarray(tensor.detach().cpu().numpy().astype(dtype, copy=False))


def _to_cpu_contiguous_f32_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """
    Return a CPU contiguous float32 tensor suitable for passing to C++ via data_ptr().
    """
    t = tensor.detach()
    if t.device.type != "cpu":
        t = t.cpu()
    if t.dtype != torch.float32:
        t = t.float()
    if not t.is_contiguous():
        t = t.contiguous()
    return t


def _pack_a_for_fpga(q_tensor: torch.Tensor, mode: int) -> np.ndarray:
    if mode == MODE_FP16:
        return _pack_fp16_a(_to_numpy_contiguous(q_tensor, np.float16))
    if mode == MODE_INT8:
        return _pack_int8_a(_to_numpy_contiguous(q_tensor, np.int8))
    if mode == MODE_INT4:
        return _pack_int4_a(_to_numpy_contiguous(q_tensor, np.int8))
    if mode == MODE_FP32:
        return _to_numpy_contiguous(q_tensor, np.float32)
    raise ValueError(f"Unsupported mode: {mode}")


def _pack_bt_for_fpga(q_weight_kt_by_n: torch.Tensor, mode: int) -> np.ndarray:
    if mode == MODE_FP16:
        return _pack_fp16_bt(_to_numpy_contiguous(q_weight_kt_by_n, np.float16))
    if mode == MODE_INT8:
        return _pack_int8_bt(_to_numpy_contiguous(q_weight_kt_by_n, np.int8))
    if mode == MODE_INT4:
        return _pack_int4_bt(_to_numpy_contiguous(q_weight_kt_by_n, np.int8))
    if mode == MODE_FP32:
        return _to_numpy_contiguous(q_weight_kt_by_n, np.float32)
    raise ValueError(f"Unsupported mode: {mode}")


def _quantize_and_pack_a_for_fpga(x_m_by_k: torch.Tensor, mode: int):
    """
    Quantize + pack activation matrix A(m, k) for accelerator input.

    Returns:
      packed_a (np.ndarray), scale (float)
    """
    if mode in (MODE_FP16, MODE_INT8, MODE_INT4) and CPP_TORCH_PTR_QUANT_PACKERS_AVAILABLE:
        x_f32 = _to_cpu_contiguous_f32_tensor(x_m_by_k)
        m, k = x_f32.shape
        packed_a, scale = accel_ip.quantize_pack_a_from_ptr(x_f32.data_ptr(), m, k, mode)
        return packed_a, float(scale)

    if mode in (MODE_FP16, MODE_INT8, MODE_INT4) and CPP_QUANT_PACKERS_AVAILABLE:
        x_np = _to_numpy_contiguous(x_m_by_k, np.float32)
        packed_a, scale = accel_ip.quantize_pack_a(x_np, mode)
        return packed_a, float(scale)

    q_input, scale = quantize_tensor(x_m_by_k, mode)
    packed_a = _pack_a_for_fpga(q_input, mode)
    return packed_a, float(scale)


def _quantize_and_pack_bt_for_fpga(b_k_by_n: torch.Tensor, mode: int):
    """
    Quantize + pack weight matrix B(k, n) in accelerator BT layout.

    Returns:
      packed_bt (np.ndarray), scale (float)
    """
    if mode in (MODE_FP16, MODE_INT8, MODE_INT4) and CPP_TORCH_PTR_QUANT_PACKERS_AVAILABLE:
        b_f32 = _to_cpu_contiguous_f32_tensor(b_k_by_n)
        k, n = b_f32.shape
        packed_bt, scale = accel_ip.quantize_pack_bt_from_ptr(b_f32.data_ptr(), k, n, mode)
        return packed_bt, float(scale)

    if mode in (MODE_FP16, MODE_INT8, MODE_INT4) and CPP_QUANT_PACKERS_AVAILABLE:
        b_np = _to_numpy_contiguous(b_k_by_n, np.float32)
        packed_bt, scale = accel_ip.quantize_pack_bt(b_np, mode)
        return packed_bt, float(scale)

    q_weight, scale = quantize_tensor(b_k_by_n, mode)
    packed_bt = _pack_bt_for_fpga(q_weight, mode)
    return packed_bt, float(scale)


def _prepare_packed_weight(weight_n_by_k: torch.Tensor, mode: int):
    """
    Convert PyTorch Linear weight [n, k] into accelerator-ready packed B^T layout.

    Returns:
      packed_weight (np.ndarray), scale_wt (float)
    """
    weight_t = weight_n_by_k.t().contiguous()  # [n, k] -> [k, n]
    packed_weight, scale_wt = _quantize_and_pack_bt_for_fpga(weight_t, mode)
    return packed_weight, scale_wt


def _execute_mixed(accel, a_ptr, b_ptr, c_ptr, m, n, k, mode, a_size, b_size, c_size):
    """
    Call the Python binding for the mixed-precision GEMM accelerator.

    Some bindings expose an extra `updateA` argument; support both signatures.
    """
    try:
        return accel_ip.xmmult_mixed_execute(
            accel,
            a_ptr,
            b_ptr,
            c_ptr,
            m,
            n,
            k,
            mode,
            1,  # updateA
            a_size,
            b_size,
            c_size,
        )
    except TypeError:
        return accel_ip.xmmult_mixed_execute(
            accel,
            a_ptr,
            b_ptr,
            c_ptr,
            m,
            n,
            k,
            mode,
            a_size,
            b_size,
            c_size,
        )


class FPGAMatMulFunction(Function):
    @staticmethod
    def forward(
        ctx,
        input,
        weight,
        bias,
        instance_ptr,
        mode,
        packed_weight=None,
        scale_wt=None,
        verbose=False,
    ):
        """
        input:  shape (m, k) or (B, S, k)
        weight: shape (n, k)  (PyTorch Linear stores weight as [out_features, in_features])
        bias:   shape (n,) or None
        """
        if verbose:
            print(f"[FPGAMatMulFunction] input={tuple(input.shape)} weight={tuple(weight.shape)} mode={mode}")

        # Flatten 3D activations to a 2D matrix for GEMM and restore shape later.
        orig_shape = input.shape
        if input.dim() == 3:
            batch_size, seq_len, in_features = input.shape
            input_flat = input.reshape(batch_size * seq_len, in_features)
        else:
            input_flat = input

        # GEMM convention used by test code and accelerator:
        # A(m, k) * B(k, n) = C(m, n)
        m = input_flat.shape[0]
        k = input_flat.shape[1]
        n = weight.shape[0]
        if verbose:
            print(f"[FPGAMatMulFunction] m={m}, n={n}, k={k}")

        # Preprocess weight (prefer cached packed buffer from FPGALinear).
        if packed_weight is None or scale_wt is None:
            packed_weight, scale_wt = _prepare_packed_weight(weight, mode)

        # Quantize and pack input activation matrix A(m, k).
        packed_input, scale_in = _quantize_and_pack_a_for_fpga(input_flat, mode)

        # Hardware output dtype depends on accumulation precision.
        hw_output_dtype = torch.int32 if mode in (MODE_INT8, MODE_INT4) else torch.float32
        hw_output = torch.zeros((m, n), dtype=hw_output_dtype, device="cpu").contiguous()

        # Single accelerator call (no chunking).
        _execute_mixed(
            instance_ptr,
            packed_input.ctypes.data,
            packed_weight.ctypes.data,
            hw_output.data_ptr(),
            m,
            n,
            k,
            mode,
            packed_input.nbytes,
            packed_weight.nbytes,
            hw_output.nbytes,
        )

        output = dequantize_tensor(hw_output, scale_in * scale_wt, mode)
        if bias is not None:
            output += bias.unsqueeze(0)
        output = output.view(*orig_shape[:-1], n)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        raise NotImplementedError("Backward pass is not implemented for FPGAMatMulFunction.")


class FPGALinear(nn.Module):
    def __init__(self, original_linear, mode, instance_ptr, verbose=FPGA_VERBOSE):
        super().__init__()
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features

        # Copy weights/bias from the original nn.Linear module.
        self.weight = nn.Parameter(original_linear.weight.data.clone())
        if original_linear.bias is not None:
            self.bias = nn.Parameter(original_linear.bias.data.clone())
        else:
            self.register_parameter("bias", None)

        self.mode = mode
        self.instance_ptr = instance_ptr
        self.verbose = verbose

        # Host-side cache for packed weights; avoids re-quantizing/re-packing every forward.
        self._cached_packed_weight = None
        self._cached_scale_wt = None
        self._cached_weight_version = None
        self._cached_mode = None

        if ENABLE_WEIGHT_PACK_CACHE:
            self._get_weight_cache()

    def invalidate_weight_cache(self):
        self._cached_packed_weight = None
        self._cached_scale_wt = None
        self._cached_weight_version = None
        self._cached_mode = None

    def _get_weight_cache(self):
        if not ENABLE_WEIGHT_PACK_CACHE:
            return _prepare_packed_weight(self.weight, self.mode)

        weight_version = getattr(self.weight, "_version", None)
        cache_valid = (
            self._cached_packed_weight is not None
            and self._cached_scale_wt is not None
            and self._cached_mode == self.mode
            and self._cached_weight_version == weight_version
        )
        if cache_valid:
            return self._cached_packed_weight, self._cached_scale_wt

        packed_weight, scale_wt = _prepare_packed_weight(self.weight, self.mode)
        self._cached_packed_weight = packed_weight
        self._cached_scale_wt = scale_wt
        self._cached_weight_version = weight_version
        self._cached_mode = self.mode
        return packed_weight, scale_wt

    def forward(self, input):
        packed_weight, scale_wt = self._get_weight_cache()
        return FPGAMatMulFunction.apply(
            input,
            self.weight,
            self.bias,
            self.instance_ptr,
            self.mode,
            packed_weight,
            scale_wt,
            self.verbose,
        )


def replace_bert_layers(model, config_map, instance_ptr, path=""):
    """
    Recursively replace `nn.Linear` layers with `FPGALinear`.

    Args:
      model:       root model/module
      config_map:  dict[layer_name_substring -> mode]
      instance_ptr: FPGA device handle
      path:        internal recursive path
    """
    for name, module in model.named_children():
        curr_path = f"{path}.{name}" if path else name

        if isinstance(module, nn.Linear):
            # Default to mode=3 (pass-through / no FPGA replacement).
            selected_mode = MODE_FP32
            for layer_key, cfg_mode in config_map.items():
                if layer_key in curr_path:
                    selected_mode = cfg_mode
                    break

            if selected_mode != MODE_FP32:
                print(f"Replacing {curr_path} with FPGA mode {selected_mode}")
                fpga_layer = FPGALinear(module, selected_mode, instance_ptr)
                setattr(model, name, fpga_layer)
        else:
            replace_bert_layers(module, config_map, instance_ptr, curr_path)

# ================== Model Confidence Display ================== #
def display_model_confidence(logits, device_name="Model"):
    """
    Converts logits to probabilities and prints a user-friendly confidence message.

    Parameters:
    logits (torch.Tensor): The raw model output (logits).
    device_name (str): Name of the device (e.g., "CPU", "FPGA") for comparison.
    """
    # Convert logits to probabilities
    probs = torch.softmax(logits, dim=1)

    # Get predicted class and confidence
    predicted_class = torch.argmax(probs, dim=1).item()
    confidence = probs[0, predicted_class].item() * 100

    # Print result
    print(f"{device_name}: The model is {confidence:.2f}% confident in predicting class {predicted_class}.")


def compute_activation_scale(activation_list, percentile=99.9, use_demo=0):
    """
    Computes a global activation scale from a calibration set of activations.
    
    Parameters:
      activation_list: List of NumPy arrays representing activations 
                       (for example, from the embedding layer).
      percentile:      The percentile to use for robust scale computation (if use_demo=0).
      use_demo:        If set to 1, uses the demo method (scale = max_abs_value/127.0);
                       otherwise, uses the robust method (scale = percentile_value/127.0).
    
    Returns:
      A scaling factor computed as:
         - Demo method: scale = (max(|activations|)) / 127.0
         - Robust method: scale = (percentile(|activations|)) / 127.0
    """
    # Concatenate all activations from the calibration samples into one array.
    all_activations = np.concatenate([act.flatten() for act in activation_list])
    
    if use_demo:
        # Demo method: use the maximum absolute value.
        act_abs_max = np.max(np.abs(all_activations))
        scale = act_abs_max / 127.0 if act_abs_max != 0 else 1.0
    else:
        # Robust method: use the specified percentile.
        act_abs_percentile = np.percentile(np.abs(all_activations), percentile)
        scale = act_abs_percentile / 127.0 if act_abs_percentile != 0 else 1.0
    
    return scale

def register_qkv_profiling_hooks(model):
    """
    为模型中的 Q, K, V 线性层注册 Profiler 钩子，以便单独统计它们的耗时。
    """
    def get_hook(name):
        def hook(module, input, output):
            # 这个上下文管理器会自动记录名为 name 的代码块耗时
            with record_function(name):
                pass 
        return hook

    # 遍历所有 Transformer 层
    for i, layer in enumerate(model.distilbert.transformer.layer):
        # 注册 Forward Pre-hook (在 forward 执行前触发)
        # 注意：为了包裹住整个 forward 执行，通常需要更复杂的 wrapper，
        # 但简单的 record_function 只能标记点。
        # 更有效的方法是使用 forward_pre_hook 和 forward_hook 配合，或者直接 wrap 模块。
        
        # 方法：直接替换 forward 方法来包裹 record_function
        # 1. Q Layer
        original_q_forward = layer.attention.q_lin.forward
        def new_q_forward(x, original=original_q_forward):
            with record_function("CPU_QKV_Linear"):
                return original(x)
        layer.attention.q_lin.forward = new_q_forward

        # 2. K Layer
        original_k_forward = layer.attention.k_lin.forward
        def new_k_forward(x, original=original_k_forward):
            with record_function("CPU_QKV_Linear"):
                return original(x)
        layer.attention.k_lin.forward = new_k_forward

        # 3. V Layer
        original_v_forward = layer.attention.v_lin.forward
        def new_v_forward(x, original=original_v_forward):
            with record_function("CPU_QKV_Linear"):
                return original(x)
        layer.attention.v_lin.forward = new_v_forward
