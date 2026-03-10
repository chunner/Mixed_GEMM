from . import accel_ip
import torch
from torch.autograd import Function
import torch.nn as nn
import numpy as np
from torch.profiler import profile, record_function, ProfilerActivity

try:
    from transformers.pytorch_utils import Conv1D as HFConv1D
except Exception:
    HFConv1D = None

MODE_FP16 = 0
MODE_INT8 = 1
MODE_INT4 = 2
MODE_FP32 = 3  # Python path keeps mode=3 as pass-through FP32.

# Performance-oriented defaults for model inference.
FPGA_VERBOSE = False
ENABLE_WEIGHT_PACK_CACHE = True
ENABLE_DEVICE_B_SLOT_CACHE = True
DEVICE_B_SLOT_ALIGN = 64

CPP_TORCH_PTR_QUANT_PACKERS_AVAILABLE = all(
    hasattr(accel_ip, name)
    for name in (
        "quantize_pack_a_from_ptr",
        "quantize_pack_bt_from_ptr",
    )
)
if not CPP_TORCH_PTR_QUANT_PACKERS_AVAILABLE:
    raise RuntimeError(
        "accel_ip is missing quantize_pack_*_from_ptr interfaces. "
        "Rebuild and deploy the updated extension module."
    )

CPP_BSLOT_CACHE_AVAILABLE = all(
    hasattr(accel_ip, name)
    for name in (
        "xmmult_mixed_bcache_reset",
        "xmmult_mixed_bcache_alloc_slot",
        "xmmult_mixed_bcache_load_slot",
        "xmmult_mixed_execute_bslot",
    )
)
CPP_BSLOT_STATS_AVAILABLE = hasattr(accel_ip, "xmmult_mixed_bcache_stats")
CPP_EXEC_PROFILE_AVAILABLE = all(
    hasattr(accel_ip, name)
    for name in (
        "xmmult_mixed_profile_reset",
        "xmmult_mixed_profile_stats",
    )
)

CPP_GROUPWISE_TORCH_PTR_QUANT_PACKERS_AVAILABLE = all(
    hasattr(accel_ip, name)
    for name in (
        "quantize_pack_a_rowwise_from_ptr",
        "quantize_pack_bt_colwise_from_ptr",
    )
)


def _select_mode_for_path(curr_path, config_map):
    """
    Match a module path against the config map using substring matching.
    """
    selected_mode = MODE_FP32
    for layer_key, cfg_mode in config_map.items():
        if layer_key in curr_path:
            selected_mode = cfg_mode
            break
    return selected_mode


# ================== Quantization Utilities ================== #
def dequantize_tensor(tensor, scale, mode):
    """
    Dequantize the input tensor to FP32 based on the specified mode.
    """
    if mode in (MODE_INT8, MODE_INT4):
        return tensor.float() / scale
    return tensor.float()


def _to_numpy_contiguous(tensor: torch.Tensor, dtype):
    return np.ascontiguousarray(tensor.detach().cpu().numpy().astype(dtype, copy=False))


def _to_numpy_f32_contiguous(array_like) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(array_like, dtype=np.float32))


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


def _required_group_k_multiple(mode: int) -> int:
    if mode == MODE_INT8:
        return 128
    if mode == MODE_INT4:
        return 256
    return 1


def _validate_group_k(mode: int, k: int, group_k: int):
    if group_k <= 0:
        raise ValueError(f"group_k must be > 0, got group_k={group_k}")
    if k % group_k != 0:
        raise ValueError(
            f"Invalid group_k for grouped quantization: mode={mode}, K={k}, group_k={group_k}, "
            f"required K % group_k == 0"
        )
    required_multiple = _required_group_k_multiple(mode)
    if group_k % required_multiple != 0:
        raise ValueError(
            f"Invalid group_k alignment: mode={mode}, K={k}, group_k={group_k}, "
            f"required_multiple={required_multiple}"
        )


def _ensure_groupwise_packers_available():
    if CPP_GROUPWISE_TORCH_PTR_QUANT_PACKERS_AVAILABLE:
        return
    raise RuntimeError(
        "accel_ip is missing group-wise quantize/pack interfaces "
        "(quantize_pack_a_rowwise_from_ptr, quantize_pack_bt_colwise_from_ptr). "
        "Rebuild and deploy the updated extension module."
    )


def _quantize_and_pack_a_for_fpga(x_m_by_k: torch.Tensor, mode: int):
    """
    Quantize + pack activation matrix A(m, k) for accelerator input.

    Returns:
      packed_a (np.ndarray), scale (float)
    """
    if mode in (MODE_FP16, MODE_INT8, MODE_INT4):
        x_f32 = _to_cpu_contiguous_f32_tensor(x_m_by_k)
        m, k = x_f32.shape
        packed_a, scale = accel_ip.quantize_pack_a_from_ptr(x_f32.data_ptr(), m, k, mode)
        return packed_a, float(scale)

    if mode == MODE_FP32:
        return _to_numpy_contiguous(x_m_by_k, np.float32), 1.0
    raise ValueError(f"Unsupported mode: {mode}")


def _quantize_and_pack_bt_for_fpga(b_k_by_n: torch.Tensor, mode: int):
    """
    Quantize + pack weight matrix B(k, n) in accelerator BT layout.

    Returns:
      packed_bt (np.ndarray), scale (float)
    """
    if mode in (MODE_FP16, MODE_INT8, MODE_INT4):
        b_f32 = _to_cpu_contiguous_f32_tensor(b_k_by_n)
        k, n = b_f32.shape
        packed_bt, scale = accel_ip.quantize_pack_bt_from_ptr(b_f32.data_ptr(), k, n, mode)
        return packed_bt, float(scale)

    if mode == MODE_FP32:
        return _to_numpy_contiguous(b_k_by_n, np.float32), 1.0
    raise ValueError(f"Unsupported mode: {mode}")


def _quantize_and_pack_a_rowwise_for_fpga(x_m_by_k: torch.Tensor, mode: int):
    """
    Quantize + pack activation matrix A(m, k) using per-row scales.

    Returns:
      packed_a (np.ndarray), scale_row (np.ndarray shape [m], float32)
    """
    if mode in (MODE_INT8, MODE_INT4, MODE_FP16):
        _ensure_groupwise_packers_available()
        x_f32 = _to_cpu_contiguous_f32_tensor(x_m_by_k)
        m, k = x_f32.shape
        packed_a, scale_row = accel_ip.quantize_pack_a_rowwise_from_ptr(x_f32.data_ptr(), m, k, mode)
        return packed_a, _to_numpy_f32_contiguous(scale_row)

    if mode == MODE_FP32:
        m = int(x_m_by_k.shape[0])
        return _to_numpy_contiguous(x_m_by_k, np.float32), np.ones((m,), dtype=np.float32)
    raise ValueError(f"Unsupported mode: {mode}")


def _quantize_and_pack_bt_colwise_for_fpga(b_k_by_n: torch.Tensor, mode: int):
    """
    Quantize + pack BT matrix B(k, n) using per-column scales.

    Returns:
      packed_bt (np.ndarray), scale_col (np.ndarray shape [n], float32)
    """
    if mode in (MODE_INT8, MODE_INT4, MODE_FP16):
        _ensure_groupwise_packers_available()
        b_f32 = _to_cpu_contiguous_f32_tensor(b_k_by_n)
        k, n = b_f32.shape
        packed_bt, scale_col = accel_ip.quantize_pack_bt_colwise_from_ptr(b_f32.data_ptr(), k, n, mode)
        return packed_bt, _to_numpy_f32_contiguous(scale_col)

    if mode == MODE_FP32:
        n = int(b_k_by_n.shape[1])
        return _to_numpy_contiguous(b_k_by_n, np.float32), np.ones((n,), dtype=np.float32)
    raise ValueError(f"Unsupported mode: {mode}")


def _prepare_packed_weight(weight_n_by_k: torch.Tensor, mode: int):
    """
    Convert PyTorch Linear weight [n, k] into accelerator-ready packed B^T layout.

    Returns:
      packed_weight (np.ndarray), scale_wt (float)
    """
    weight_t = weight_n_by_k.t().contiguous()  # [n, k] -> [k, n]
    packed_weight, scale_wt = _quantize_and_pack_bt_for_fpga(weight_t, mode)
    return packed_weight, scale_wt


def _prepare_packed_weight_groupwise(weight_n_by_k: torch.Tensor, mode: int, group_k: int):
    """
    Group-wise weight preprocessing on B^T[k, n] with per-column scales per K-group.

    Returns:
      packed_weight_groups (List[np.ndarray]), scale_wt_groups (List[np.ndarray shape [n]])
    """
    weight_t = _to_cpu_contiguous_f32_tensor(weight_n_by_k.t().contiguous())  # [n, k] -> [k, n]
    k, _n = weight_t.shape
    _validate_group_k(mode, int(k), int(group_k))

    packed_weight_groups = []
    scale_wt_groups = []
    for start in range(0, int(k), int(group_k)):
        end = start + int(group_k)
        w_group = weight_t[start:end, :].contiguous()
        packed_group, scale_wt_col = _quantize_and_pack_bt_colwise_for_fpga(w_group, mode)
        packed_weight_groups.append(packed_group)
        scale_wt_groups.append(scale_wt_col)
    return packed_weight_groups, scale_wt_groups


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


def _execute_mixed_bslot(accel, a_ptr, b_slot_id, c_ptr, m, n, k, mode, a_size, c_size):
    """
    Execute using a device-cached B slot (weight already loaded on device).
    """
    return accel_ip.xmmult_mixed_execute_bslot(
        accel,
        a_ptr,
        b_slot_id,
        c_ptr,
        m,
        n,
        k,
        mode,
        a_size,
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
        device_b_slot_id=-1,
        group_k=0,
        packed_weight_groups=None,
        scale_wt_groups=None,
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

        grouped_exec = mode in (MODE_INT8, MODE_INT4) and int(group_k) > 0

        if grouped_exec:
            _validate_group_k(mode, int(k), int(group_k))
            _ensure_groupwise_packers_available()

            if packed_weight_groups is None or scale_wt_groups is None:
                packed_weight_groups, scale_wt_groups = _prepare_packed_weight_groupwise(weight, mode, int(group_k))

            if len(packed_weight_groups) != len(scale_wt_groups):
                raise RuntimeError(
                    f"Invalid grouped weight cache: packed_groups={len(packed_weight_groups)}, "
                    f"scale_groups={len(scale_wt_groups)}"
                )

            x_f32 = _to_cpu_contiguous_f32_tensor(input_flat)
            output = torch.zeros((m, n), dtype=torch.float32, device="cpu").contiguous()

            num_groups = k // int(group_k)
            if num_groups != len(packed_weight_groups):
                raise RuntimeError(
                    f"Grouped cache size mismatch: mode={mode}, K={k}, group_k={group_k}, "
                    f"expected_groups={num_groups}, got={len(packed_weight_groups)}"
                )

            for group_idx in range(num_groups):
                start = group_idx * int(group_k)
                end = start + int(group_k)
                x_group = x_f32[:, start:end].contiguous()
                packed_input, scale_in_row = _quantize_and_pack_a_rowwise_for_fpga(x_group, mode)

                hw_output = torch.zeros((m, n), dtype=torch.int32, device="cpu").contiguous()
                packed_weight_group = packed_weight_groups[group_idx]
                _execute_mixed(
                    instance_ptr,
                    packed_input.ctypes.data,
                    packed_weight_group.ctypes.data,
                    hw_output.data_ptr(),
                    m,
                    n,
                    int(group_k),
                    mode,
                    packed_input.nbytes,
                    packed_weight_group.nbytes,
                    hw_output.nbytes,
                )

                scale_in_t = torch.from_numpy(_to_numpy_f32_contiguous(scale_in_row)).view(m, 1)
                scale_w_t = torch.from_numpy(_to_numpy_f32_contiguous(scale_wt_groups[group_idx])).view(1, n)
                output += hw_output.float() / (scale_in_t * scale_w_t)
        else:
            # Preprocess weight (prefer cached packed buffer from FPGALinear).
            use_b_slot = device_b_slot_id is not None and device_b_slot_id >= 0

            if scale_wt is None or (not use_b_slot and packed_weight is None):
                packed_weight, scale_wt = _prepare_packed_weight(weight, mode)

            # Quantize and pack input activation matrix A(m, k).
            packed_input, scale_in = _quantize_and_pack_a_for_fpga(input_flat, mode)

            # Hardware output dtype depends on accumulation precision.
            hw_output_dtype = torch.int32 if mode in (MODE_INT8, MODE_INT4) else torch.float32
            hw_output = torch.zeros((m, n), dtype=hw_output_dtype, device="cpu").contiguous()

            # Single accelerator call (no chunking).
            if use_b_slot:
                _execute_mixed_bslot(
                    instance_ptr,
                    packed_input.ctypes.data,
                    int(device_b_slot_id),
                    hw_output.data_ptr(),
                    m,
                    n,
                    k,
                    mode,
                    packed_input.nbytes,
                    hw_output.nbytes,
                )
            else:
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
    def __init__(self, original_linear, mode, instance_ptr, verbose=FPGA_VERBOSE, group_k=0):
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
        requested_group_k = int(group_k)
        self.group_k = requested_group_k if self.mode in (MODE_INT8, MODE_INT4) and requested_group_k > 0 else 0
        self._group_mode_enabled = self.group_k > 0

        # Host-side cache for packed weights; avoids re-quantizing/re-packing every forward.
        self._cached_packed_weight = None
        self._cached_scale_wt = None
        self._cached_weight_version = None
        self._cached_mode = None
        self._cached_group_packed_weights = None
        self._cached_group_scale_wt = None
        self._cached_group_weight_version = None
        self._cached_group_mode = None
        self._cached_group_k = None

        self._device_b_slot_id = -1
        self._device_b_slot_enabled = (
            ENABLE_DEVICE_B_SLOT_CACHE
            and CPP_BSLOT_CACHE_AVAILABLE
            and self.mode != MODE_FP32
            and not self._group_mode_enabled
        )
        self._device_b_slot_loaded = False
        self._device_b_slot_failed = False

        if ENABLE_WEIGHT_PACK_CACHE:
            if self._group_mode_enabled:
                self._get_group_weight_cache()
            else:
                self._get_weight_cache()
        if self._device_b_slot_enabled:
            self._ensure_device_b_slot()

    def get_cache_status(self):
        if self._group_mode_enabled:
            packed_weight_bytes = int(
                sum(buf.nbytes for buf in (self._cached_group_packed_weights or []))
            )
            host_weight_cached = self._cached_group_packed_weights is not None
        else:
            packed_weight_bytes = 0
            if self._cached_packed_weight is not None:
                packed_weight_bytes = int(self._cached_packed_weight.nbytes)
            host_weight_cached = self._cached_packed_weight is not None
        return {
            "mode": int(self.mode),
            "group_k": int(self.group_k),
            "group_mode_enabled": bool(self._group_mode_enabled),
            "host_weight_cached": host_weight_cached,
            "packed_weight_bytes": packed_weight_bytes,
            "device_b_slot_enabled": bool(self._device_b_slot_enabled),
            "device_b_slot_id": int(self._device_b_slot_id),
            "device_b_slot_loaded": bool(self._device_b_slot_loaded),
            "device_b_slot_failed": bool(self._device_b_slot_failed),
        }

    def invalidate_weight_cache(self):
        self._cached_packed_weight = None
        self._cached_scale_wt = None
        self._cached_weight_version = None
        self._cached_mode = None
        self._cached_group_packed_weights = None
        self._cached_group_scale_wt = None
        self._cached_group_weight_version = None
        self._cached_group_mode = None
        self._cached_group_k = None
        self._device_b_slot_loaded = False

    def _ensure_device_b_slot(self):
        """
        Allocate and/or load the current layer's packed weight into a device-side B cache slot.
        """
        if not self._device_b_slot_enabled or self._device_b_slot_failed or self._group_mode_enabled:
            return False

        packed_weight, _ = self._get_weight_cache()

        if self._device_b_slot_id < 0:
            slot_id = accel_ip.xmmult_mixed_bcache_alloc_slot(
                self.instance_ptr,
                int(packed_weight.nbytes),
                DEVICE_B_SLOT_ALIGN,
            )
            if slot_id < 0:
                self._device_b_slot_failed = True
                if self.verbose:
                    print(
                        f"[FPGALinear] Failed to allocate B slot for layer "
                        f"(mode={self.mode}, bytes={packed_weight.nbytes}); fallback to host B memcpy."
                    )
                return False
            self._device_b_slot_id = int(slot_id)

        rc = accel_ip.xmmult_mixed_bcache_load_slot(
            self.instance_ptr,
            int(self._device_b_slot_id),
            int(packed_weight.ctypes.data),
            int(packed_weight.nbytes),
        )
        if rc != 0:
            self._device_b_slot_failed = True
            if self.verbose:
                print(f"[FPGALinear] Failed to load B slot {self._device_b_slot_id}; fallback to host B memcpy.")
            return False

        self._device_b_slot_loaded = True
        return True

    def _get_weight_cache(self):
        if self._group_mode_enabled:
            raise RuntimeError("Scalar weight cache should not be used when group_k > 0.")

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

        # If the weight changes (unlikely during inference), reload the device B slot.
        if self._device_b_slot_enabled and self._device_b_slot_id >= 0:
            self._device_b_slot_loaded = False
            self._ensure_device_b_slot()

        return packed_weight, scale_wt

    def _get_group_weight_cache(self):
        if not self._group_mode_enabled:
            raise RuntimeError("Group weight cache requested while group mode is disabled.")

        if not ENABLE_WEIGHT_PACK_CACHE:
            return _prepare_packed_weight_groupwise(self.weight, self.mode, self.group_k)

        weight_version = getattr(self.weight, "_version", None)
        cache_valid = (
            self._cached_group_packed_weights is not None
            and self._cached_group_scale_wt is not None
            and self._cached_group_mode == self.mode
            and self._cached_group_weight_version == weight_version
            and self._cached_group_k == self.group_k
        )
        if cache_valid:
            return self._cached_group_packed_weights, self._cached_group_scale_wt

        packed_weights, scale_wt_groups = _prepare_packed_weight_groupwise(self.weight, self.mode, self.group_k)
        self._cached_group_packed_weights = packed_weights
        self._cached_group_scale_wt = scale_wt_groups
        self._cached_group_weight_version = weight_version
        self._cached_group_mode = self.mode
        self._cached_group_k = self.group_k
        return packed_weights, scale_wt_groups

    def forward(self, input):
        if self._group_mode_enabled:
            packed_weight_groups, scale_wt_groups = self._get_group_weight_cache()
            return FPGAMatMulFunction.apply(
                input,
                self.weight,
                self.bias,
                self.instance_ptr,
                self.mode,
                None,
                None,
                self.verbose,
                -1,
                self.group_k,
                packed_weight_groups,
                scale_wt_groups,
            )

        packed_weight, scale_wt = self._get_weight_cache()
        if self._device_b_slot_enabled and not self._device_b_slot_loaded and not self._device_b_slot_failed:
            self._ensure_device_b_slot()
        device_b_slot_id = self._device_b_slot_id if self._device_b_slot_loaded else -1
        return FPGAMatMulFunction.apply(
            input,
            self.weight,
            self.bias,
            self.instance_ptr,
            self.mode,
            packed_weight,
            scale_wt,
            self.verbose,
            device_b_slot_id,
            0,
            None,
            None,
        )


def convert_hf_conv1d_to_linear(model, path="", verbose=True):
    """
    Recursively convert Hugging Face `Conv1D` modules (used by GPT-2) to `nn.Linear`.

    HF Conv1D stores weight as [in_features, out_features], while nn.Linear stores
    it as [out_features, in_features]. This conversion preserves forward behavior.

    Returns:
      int: number of converted modules
    """
    if HFConv1D is None:
        return 0

    converted = 0
    for name, module in model.named_children():
        curr_path = f"{path}.{name}" if path else name

        if isinstance(module, HFConv1D):
            in_features, out_features = module.weight.shape
            linear = nn.Linear(
                int(in_features),
                int(out_features),
                bias=(module.bias is not None),
            ).to(device=module.weight.device, dtype=module.weight.dtype)

            with torch.no_grad():
                linear.weight.copy_(module.weight.data.t().contiguous())
                if module.bias is not None:
                    linear.bias.copy_(module.bias.data)

            linear.train(module.training)
            setattr(model, name, linear)
            converted += 1

            if verbose:
                print(
                    f"Converted {curr_path} from HF Conv1D to nn.Linear "
                    f"({in_features} -> {out_features})"
                )
        else:
            converted += convert_hf_conv1d_to_linear(module, curr_path, verbose=verbose)

    return converted


def replace_linear_layers(model, config_map, instance_ptr, path="", group_k=0):
    """
    Recursively replace `nn.Linear` layers with `FPGALinear`.

    Args:
      model:       root model/module
      config_map:  dict[layer_name_substring -> mode]
      instance_ptr: FPGA device handle
      path:        internal recursive path
      group_k:     global K-group size for INT8/INT4 grouped quantization (0 disables group mode)
    """
    if path == "" and ENABLE_DEVICE_B_SLOT_CACHE and CPP_BSLOT_CACHE_AVAILABLE:
        accel_ip.xmmult_mixed_bcache_reset(instance_ptr)

    for name, module in model.named_children():
        curr_path = f"{path}.{name}" if path else name

        if isinstance(module, nn.Linear):
            # Default to mode=3 (pass-through / no FPGA replacement).
            selected_mode = _select_mode_for_path(curr_path, config_map)

            if selected_mode != MODE_FP32:
                print(f"Replacing {curr_path} with FPGA mode {selected_mode}")
                fpga_layer = FPGALinear(module, selected_mode, instance_ptr, group_k=group_k)
                setattr(model, name, fpga_layer)
        else:
            replace_linear_layers(module, config_map, instance_ptr, curr_path, group_k=group_k)


def replace_bert_layers(model, config_map, instance_ptr, path="", group_k=0):
    """
    Backward-compatible alias. Prefer `replace_linear_layers` for new code.
    """
    return replace_linear_layers(model, config_map, instance_ptr, path, group_k=group_k)


def get_device_bcache_stats(instance_ptr):
    """
    Return device-side B cache stats dict if supported, else None.
    """
    if not (ENABLE_DEVICE_B_SLOT_CACHE and CPP_BSLOT_CACHE_AVAILABLE and CPP_BSLOT_STATS_AVAILABLE):
        return None
    return dict(accel_ip.xmmult_mixed_bcache_stats(instance_ptr))


def reset_device_profile_stats(instance_ptr):
    """
    Reset driver-side execute-stage profiling stats if supported.
    """
    if not CPP_EXEC_PROFILE_AVAILABLE:
        return False
    accel_ip.xmmult_mixed_profile_reset(instance_ptr)
    return True


def get_device_profile_stats(instance_ptr):
    """
    Return driver-side execute-stage profiling stats dict if supported, else None.
    """
    if not CPP_EXEC_PROFILE_AVAILABLE:
        return None
    return dict(accel_ip.xmmult_mixed_profile_stats(instance_ptr))


def collect_fpga_layer_cache_status(model):
    """
    Collect per-layer FPGA cache/preload status for all FPGALinear modules.
    """
    rows = []
    for name, module in model.named_modules():
        if isinstance(module, FPGALinear):
            status = module.get_cache_status()
            status["layer"] = name
            rows.append(status)
    return rows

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


# def compute_activation_scale(activation_list, percentile=99.9, use_demo=0):
#     """
#     Computes a global activation scale from a calibration set of activations.
    
#     Parameters:
#       activation_list: List of NumPy arrays representing activations 
#                        (for example, from the embedding layer).
#       percentile:      The percentile to use for robust scale computation (if use_demo=0).
#       use_demo:        If set to 1, uses the demo method (scale = max_abs_value/127.0);
#                        otherwise, uses the robust method (scale = percentile_value/127.0).
    
#     Returns:
#       A scaling factor computed as:
#          - Demo method: scale = (max(|activations|)) / 127.0
#          - Robust method: scale = (percentile(|activations|)) / 127.0
#     """
#     # Concatenate all activations from the calibration samples into one array.
#     all_activations = np.concatenate([act.flatten() for act in activation_list])
    
#     if use_demo:
#         # Demo method: use the maximum absolute value.
#         act_abs_max = np.max(np.abs(all_activations))
#         scale = act_abs_max / 127.0 if act_abs_max != 0 else 1.0
#     else:
#         # Robust method: use the specified percentile.
#         act_abs_percentile = np.percentile(np.abs(all_activations), percentile)
#         scale = act_abs_percentile / 127.0 if act_abs_percentile != 0 else 1.0
    
#     return scale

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
