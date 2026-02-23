import accel_ip
import torch
from torch.autograd import Function
import torch.nn as nn
import numpy as np
from torch.profiler import profile, record_function, ProfilerActivity
#================== Quantization Utilities =================#
def quantize_tensor(tensor, mode):
    """
    Quantize the input tensor based on the specified mode.
    Mode: 0-Int8, 1-Int4, 2-FP16, 3-FP32
    return quantized_tensor, scale
    """
    if mode == 3: # FP32
        return tensor.contiguous(), 1.0
    elif mode == 2: # FP16
        return tensor.half().contiguous(), 1.0
    elif mode == 0: # Int8
        abs_max = tensor.abs().max()
        scale = 127.0 / abs_max
        quantize_tensor = (tensor * scale).round().clamp(-128, 127).to(torch.int8)
        return quantize_tensor.contiguous(), scale
    elif mode == 1: # Int4
        abs_max = tensor.abs().max()
        scale = 7.0 / abs_max
        quantize_tensor = (tensor * scale).round().clamp(-8, 7).to(torch.int8)
        return quantize_tensor.contiguous(), scale

def dequantize_tensor(tensor, scale, mode):
    """
    Dequantize the input tensor to FP32 based on the specified mode.
    """
    if mode in [0, 1]: # Int8 or Int4
        return tensor.float() / scale
    return tensor.float()


class FPGAMatMulFunction(Function):
    @staticmethod
    def forward(ctx, input, weight, bias, instance_ptr, mode):
        """
        input: may be 2D (N, D) or 3D (B, S, D). In case of 3D input,
        the tensor is reshaped to 2D for matrix multiplication and then reshaped back.
        weight: 2D tensor (M, K)
        bias: 1D tensor (M,) or None
        """
        # 1. dimension handling
        print("[FPGAMatMulFunction] : input shape:", input.shape, "weight shape:", weight.shape)
        orig_shape = input.shape
        if input.dim() == 3:
            B, S, D = input.shape 
            input_flat = input.reshape(B * S, D)
        else:
            input_flat = input

        # Unify with test.py convention: A(m, k) * B(k, n) = C(m, n)
        m = input_flat.shape[0]
        k = input_flat.shape[1]
        n = weight.shape[0]
        print("m:", m, "n:", n, "k:", k)

        # 2. quantize weight
        weight_T = weight.t().contiguous() # [n, k] -> [k, n]
        q_weight, scale_wt = quantize_tensor(weight_T, mode)

        # 3. config output tensor
        final_dtype = torch.float32
        final_output = torch.zeros((m, n), dtype=final_dtype, device='cpu')
        hw_output_dtype = torch.int32 if mode in [0, 1] else torch.float32

        # 4. FPGA matmul
        MAX_HW_M = 64
        for start_row in range(0, m, MAX_HW_M):
            end_row = min(start_row + MAX_HW_M, m)
            current_chunk_m = end_row - start_row

            input_chunk = input_flat[start_row:end_row, :] # [current_chunk_m, k]
            q_input_chunk , scale_in = quantize_tensor(input_chunk, mode)
            output_chunk = torch.zeros((current_chunk_m, n), dtype=hw_output_dtype, device='cpu').contiguous()

            accel_ip.xmmult_mixed_execute(
                instance_ptr,
                q_input_chunk.data_ptr(),
                q_weight.data_ptr(),
                output_chunk.data_ptr(),
                current_chunk_m,
                n,
                k,
                mode,
                # 1, # updateA
                q_input_chunk.nbytes,
                q_weight.nbytes,
                output_chunk.nbytes
            )
            output_chunk = dequantize_tensor(output_chunk, scale_in * scale_wt, mode)
            final_output[start_row:end_row, :] = output_chunk
        if bias is not None:
            final_output += bias.unsqueeze(0)
        final_output = final_output.view(*orig_shape[:-1], n)
        
        return final_output 

    @staticmethod
    def backward(ctx, grad_output):
        raise NotImplementedError("Backward pass is not implemented for FPGAMatMulFunction.")


class FPGALinear(nn.Module):
    def __init__(self, original_linear, mode, instance_ptr):
        super().__init__()
        self.in_features = original_linear.in_features
        self.out_features = original_linear.out_features

        # copy weights and bias
        self.weight = nn.Parameter(original_linear.weight.data.clone())
        if original_linear.bias is not None:
            self.bias = nn.Parameter(original_linear.bias.data.clone())
        else:
            self.register_parameter('bias', None)

        self.mode = mode
        self.instace_ptr = instance_ptr
        
    def forward(self, input):
        return FPGAMatMulFunction.apply(
            input,
            self.weight,
            self.bias,
            self.instace_ptr,
            self.mode
        )


def replace_bert_layers(model, config_map, instance_ptr, path=''):
    """
    递归遍历模型，替换 Linear 层
    config_map: 字典，key 是层名称(regex或全名), value 是 mode (int)
    """
    for name, module in model.named_children():
        curr_path = f"{path}.{name}" if path else name
        
        if isinstance(module, nn.Linear):
            # 确定当前层应该用什么精度
            # 默认 FP32 (Mode 3)，如果在 config_map 里则覆盖
            selected_mode = 3 
            for layer_key, mode in config_map.items():
                if layer_key in curr_path:
                    selected_mode = mode
                    break
            
            # 只有当非 FP32 或显式要求加速时才替换
            if selected_mode != 3: 
                if True:
                    print(f"Replacing {curr_path} with FPGA Mode {selected_mode}")
                    fpga_layer = FPGALinear(module, selected_mode, instance_ptr)
                    setattr(model, name, fpga_layer)
        
        else:
            # 递归处理子模块 (如 Attention 块内部)
            replace_bert_layers(module, config_map, instance_ptr, curr_path)

#================== Model Confidence Display =================#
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
