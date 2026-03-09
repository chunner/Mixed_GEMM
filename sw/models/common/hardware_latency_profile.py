import json
import os
import time
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

from sw.driver.python_api import accel_ip
from sw.driver.python_api.tool import FPGALinear


def _clone_model_inputs_to_cpu(model_inputs: dict) -> dict:
    cloned = {}
    for key, value in model_inputs.items():
        if torch.is_tensor(value):
            cloned[key] = value.detach().cpu()
        else:
            cloned[key] = value
    return cloned


def collect_layer_input_samples(
    model,
    layer_names: Sequence[str],
    input_batches: Sequence[dict],
) -> Dict[str, List[torch.Tensor]]:
    """
    Run the model on representative inputs and capture each target linear layer's input tensor.
    """
    named_modules = dict(model.named_modules())
    input_samples: Dict[str, List[torch.Tensor]] = {str(name): [] for name in layer_names}
    hooks = []

    missing = [str(name) for name in layer_names if str(name) not in named_modules]
    if missing:
        preview = ", ".join(missing[:5])
        raise KeyError(f"Missing target layers when collecting latency samples: {preview}")

    for layer_name in layer_names:
        module = named_modules[str(layer_name)]
        if not isinstance(module, torch.nn.Linear):
            raise TypeError(f"Target layer `{layer_name}` must be nn.Linear, got: {type(module).__name__}")

        def _make_hook(curr_name: str):
            def _hook(_module, inputs):
                if not inputs:
                    raise RuntimeError(f"Layer `{curr_name}` received no positional inputs during profiling.")
                tensor = inputs[0]
                if not torch.is_tensor(tensor):
                    raise TypeError(
                        f"Layer `{curr_name}` input must be a torch.Tensor, got: {type(tensor).__name__}"
                    )
                input_samples[curr_name].append(tensor.detach().cpu().contiguous())

            return _hook

        hooks.append(module.register_forward_pre_hook(_make_hook(str(layer_name))))

    try:
        with torch.no_grad():
            for batch in input_batches:
                model(**_clone_model_inputs_to_cpu(batch))
    finally:
        for hook in hooks:
            hook.remove()

    for layer_name, samples in input_samples.items():
        if not samples:
            raise RuntimeError(f"No input samples were captured for layer `{layer_name}`.")

    return input_samples


def _mode_label(mode: int, mode_name_map: dict) -> str:
    return str(mode_name_map[int(mode)])


def _reset_device_bcache(instance_ptr):
    if hasattr(accel_ip, "xmmult_mixed_bcache_reset"):
        accel_ip.xmmult_mixed_bcache_reset(instance_ptr)


def profile_fpga_linear_layer_latency(
    original_linear: torch.nn.Linear,
    input_samples: Sequence[torch.Tensor],
    instance_ptr,
    search_modes: Iterable[int],
    mode_name_map: dict,
    group_k: int = 0,
    warmup_runs: int = 2,
    repeat_runs: int = 10,
    verbose: bool = False,
) -> Dict[str, dict]:
    """
    Benchmark one nn.Linear on the FPGA path for each mode using captured real activations.
    """
    results: Dict[str, dict] = {}

    for mode in search_modes:
        mode_int = int(mode)
        mode_name = _mode_label(mode_int, mode_name_map)

        # Temporary FPGALinear instances preload packed weights into the device-side B-cache.
        # Reset the cache between modes so layer-wise profiling does not exhaust device slots.
        _reset_device_bcache(instance_ptr)
        fpga_linear = FPGALinear(
            original_linear,
            mode_int,
            instance_ptr,
            verbose=verbose,
            group_k=int(group_k),
        )

        measurements_ms: List[float] = []
        with torch.no_grad():
            for sample in input_samples:
                sample_cpu = sample.detach().cpu().contiguous()
                for _ in range(max(int(warmup_runs), 0)):
                    fpga_linear(sample_cpu)
                for _ in range(max(int(repeat_runs), 1)):
                    start = time.perf_counter()
                    fpga_linear(sample_cpu)
                    measurements_ms.append((time.perf_counter() - start) * 1000.0)

        stats = np.asarray(measurements_ms, dtype=np.float64)
        results[mode_name] = {
            "mean": float(np.mean(stats)),
            "p50": float(np.percentile(stats, 50)),
            "p95": float(np.percentile(stats, 95)),
            "min": float(np.min(stats)),
            "max": float(np.max(stats)),
            "num_samples": int(stats.size),
        }

    _reset_device_bcache(instance_ptr)
    return results


def generate_layerwise_fpga_latency_profile(
    model,
    layer_specs,
    input_batches: Sequence[dict],
    instance_ptr,
    output_path: Optional[str] = None,
    search_modes: Iterable[int] = (0, 1, 2),
    mode_name_map: Optional[dict] = None,
    group_k: int = 0,
    warmup_runs: int = 2,
    repeat_runs: int = 10,
    arch: Optional[str] = None,
    print_summary: bool = True,
) -> dict:
    """
    Build a layer-wise latency table by replaying each candidate layer on target hardware.
    """
    if mode_name_map is None:
        raise ValueError("A mode_name_map must be provided to label latency results.")

    if not layer_specs:
        raise RuntimeError("No candidate layers were provided for hardware latency profiling.")
    if not input_batches:
        raise RuntimeError("No representative input batches were provided for hardware latency profiling.")

    layer_names = [str(spec["name"]) for spec in layer_specs]
    captured_inputs = collect_layer_input_samples(model, layer_names, input_batches)
    named_modules = dict(model.named_modules())

    layers_payload = {}
    totals_by_mode = {_mode_label(mode, mode_name_map): 0.0 for mode in search_modes}
    total_layers = len(layer_specs)

    for idx, spec in enumerate(layer_specs, start=1):
        layer_name = str(spec["name"])
        module = named_modules[layer_name]
        stats_by_mode = profile_fpga_linear_layer_latency(
            original_linear=module,
            input_samples=captured_inputs[layer_name],
            instance_ptr=instance_ptr,
            search_modes=search_modes,
            mode_name_map=mode_name_map,
            group_k=int(group_k),
            warmup_runs=int(warmup_runs),
            repeat_runs=int(repeat_runs),
        )

        latency_ms = {}
        for mode_name, stats in stats_by_mode.items():
            mean_ms = float(stats["mean"])
            latency_ms[mode_name] = mean_ms
            totals_by_mode[mode_name] += mean_ms

        layers_payload[layer_name] = {
            "latency_ms": latency_ms,
            "latency_stats_ms": stats_by_mode,
            "metadata": {
                "in_features": int(spec["in_features"]),
                "out_features": int(spec["out_features"]),
                "weight_params": int(spec["weight_params"]),
                "macs": int(spec["macs"]),
                "sample_shapes": [list(sample.shape) for sample in captured_inputs[layer_name]],
            },
        }

        if print_summary:
            mode_parts = [
                f"{mode_name}={latency_ms[mode_name]:.3f} ms"
                for mode_name in sorted(latency_ms.keys())
            ]
            print(f"[LatencyProfile {idx:03d}/{total_layers}] {layer_name}: " + ", ".join(mode_parts))

    payload = {
        "meta": {
            "generator": "hardware_latency_profile.py",
            "method": "layerwise_fpga_latency_profile",
            "arch": arch,
            "warmup_runs": int(warmup_runs),
            "repeat_runs": int(repeat_runs),
            "profile_batches": int(len(input_batches)),
            "group_k": int(group_k),
            "search_modes": [_mode_label(mode, mode_name_map) for mode in search_modes],
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "full_model_totals_ms": totals_by_mode,
        },
        "layers": layers_payload,
    }

    if print_summary:
        total_parts = [
            f"all_{mode_name.lower()}={totals_by_mode[mode_name]:.3f} ms"
            for mode_name in [_mode_label(mode, mode_name_map) for mode in search_modes]
        ]
        print("[LatencyProfile] total linear-layer latency: " + ", ".join(total_parts))

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        if print_summary:
            print(f"[LatencyProfile] wrote hardware latency table to {output_path}")

    return payload
