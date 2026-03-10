import argparse
import math
import statistics
import time

import torch

from sw.driver.python_api import accel_ip
from sw.driver.python_api import tool as fpga_tool


MODE_NAME_TO_ID = {
    "fp16": fpga_tool.MODE_FP16,
    "int8": fpga_tool.MODE_INT8,
    "int4": fpga_tool.MODE_INT4,
}

MODE_ID_TO_NAME = {
    fpga_tool.MODE_FP16: "FP16",
    fpga_tool.MODE_INT8: "INT8",
    fpga_tool.MODE_INT4: "INT4",
}


def _summary(values):
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    ordered = sorted(float(v) for v in values)
    return {
        "mean": statistics.fmean(ordered),
        "p50": ordered[len(ordered) // 2],
        "p95": ordered[min(len(ordered) - 1, math.ceil(len(ordered) * 0.95) - 1)],
        "min": ordered[0],
        "max": ordered[-1],
    }


def _format_summary(name, stats):
    return (
        f"{name}: mean={stats['mean']:.3f} ms, "
        f"p50={stats['p50']:.3f} ms, p95={stats['p95']:.3f} ms, "
        f"min={stats['min']:.3f} ms, max={stats['max']:.3f} ms"
    )


def _torch_linear_baseline(linear, x, warmup, repeat):
    samples = []
    with torch.no_grad():
        for _ in range(max(int(warmup), 0)):
            linear(x)
        for _ in range(max(int(repeat), 1)):
            t0 = time.perf_counter()
            linear(x)
            samples.append((time.perf_counter() - t0) * 1000.0)
    return _summary(samples)


def _build_fpga_linear(accel_ptr, linear, mode_id, use_bslot):
    old_bslot = fpga_tool.ENABLE_DEVICE_B_SLOT_CACHE
    fpga_tool.ENABLE_DEVICE_B_SLOT_CACHE = bool(use_bslot)
    try:
        return fpga_tool.FPGALinear(linear, mode_id, accel_ptr, verbose=False, group_k=0)
    finally:
        fpga_tool.ENABLE_DEVICE_B_SLOT_CACHE = old_bslot


def _run_profile_once(accel_ptr, fpga_linear, x_cpu, pack_weight_each_run):
    mode_id = int(fpga_linear.mode)
    weight = fpga_linear.weight
    use_bslot = bool(fpga_linear._device_b_slot_loaded)

    t_total0 = time.perf_counter()

    t0 = time.perf_counter()
    packed_input, scale_in = fpga_tool._quantize_and_pack_a_for_fpga(x_cpu, mode_id)
    pack_input_ms = (time.perf_counter() - t0) * 1000.0

    pack_weight_ms = 0.0
    packed_weight = None
    scale_wt = None
    if use_bslot:
        _, scale_wt = fpga_linear._get_weight_cache()
    elif pack_weight_each_run:
        t0 = time.perf_counter()
        packed_weight, scale_wt = fpga_tool._prepare_packed_weight(weight, mode_id)
        pack_weight_ms = (time.perf_counter() - t0) * 1000.0
    else:
        packed_weight, scale_wt = fpga_linear._get_weight_cache()

    hw_output_dtype = torch.int32 if mode_id in (fpga_tool.MODE_INT8, fpga_tool.MODE_INT4) else torch.float32
    hw_output = torch.zeros((x_cpu.shape[0], fpga_linear.out_features), dtype=hw_output_dtype, device="cpu").contiguous()

    fpga_tool.reset_device_profile_stats(accel_ptr)
    t0 = time.perf_counter()
    if use_bslot:
        fpga_tool._execute_mixed_bslot(
            accel_ptr,
            packed_input.ctypes.data,
            int(fpga_linear._device_b_slot_id),
            hw_output.data_ptr(),
            int(x_cpu.shape[0]),
            int(fpga_linear.out_features),
            int(fpga_linear.in_features),
            mode_id,
            int(packed_input.nbytes),
            int(hw_output.nbytes),
        )
    else:
        fpga_tool._execute_mixed(
            accel_ptr,
            packed_input.ctypes.data,
            packed_weight.ctypes.data,
            hw_output.data_ptr(),
            int(x_cpu.shape[0]),
            int(fpga_linear.out_features),
            int(fpga_linear.in_features),
            mode_id,
            int(packed_input.nbytes),
            int(packed_weight.nbytes),
            int(hw_output.nbytes),
        )
    execute_wall_ms = (time.perf_counter() - t0) * 1000.0
    driver_stats = fpga_tool.get_device_profile_stats(accel_ptr) or {}

    t0 = time.perf_counter()
    output = fpga_tool.dequantize_tensor(hw_output, scale_in * scale_wt, mode_id)
    dequant_ms = (time.perf_counter() - t0) * 1000.0

    bias_ms = 0.0
    if fpga_linear.bias is not None:
        t0 = time.perf_counter()
        output += fpga_linear.bias.unsqueeze(0)
        bias_ms = (time.perf_counter() - t0) * 1000.0

    total_wall_ms = (time.perf_counter() - t_total0) * 1000.0
    return {
        "pack_input_ms": pack_input_ms,
        "pack_weight_ms": pack_weight_ms,
        "execute_wall_ms": execute_wall_ms,
        "dequant_ms": dequant_ms,
        "bias_ms": bias_ms,
        "total_wall_ms": total_wall_ms,
        "driver_stats": driver_stats,
        "output": output,
    }


def main():
    parser = argparse.ArgumentParser(description="Detailed profiling for one FPGA linear call")
    parser.add_argument("--pci", type=str, required=True, help="PCI address of FPGA device")
    parser.add_argument("--m", type=int, default=64, help="Rows of activation matrix A")
    parser.add_argument("--n", type=int, default=768, help="Output features N")
    parser.add_argument("--k", type=int, default=768, help="Input features K")
    parser.add_argument("--mode", choices=sorted(MODE_NAME_TO_ID.keys()), default="int8")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--use-bslot", choices=["on", "off"], default="on")
    parser.add_argument(
        "--pack-weight-each-run",
        action="store_true",
        help="Bypass host packed-weight cache to expose weight preprocessing cost per call.",
    )
    parser.add_argument(
        "--compare-torch",
        action="store_true",
        help="Also benchmark the same linear on CPU with torch.nn.Linear.",
    )
    args = parser.parse_args()

    mode_id = MODE_NAME_TO_ID[args.mode]
    use_bslot = args.use_bslot == "on"
    if args.pack_weight_each_run and use_bslot:
        raise ValueError("--pack-weight-each-run is incompatible with --use-bslot=on")

    if args.n % 32 != 0:
        raise ValueError("N must be a multiple of 32 for the current kernel.")
    if mode_id == fpga_tool.MODE_FP16 and args.k % 64 != 0:
        raise ValueError("FP16 mode requires K % 64 == 0.")
    if mode_id == fpga_tool.MODE_INT8 and args.k % 128 != 0:
        raise ValueError("INT8 mode requires K % 128 == 0.")
    if mode_id == fpga_tool.MODE_INT4 and args.k % 256 != 0:
        raise ValueError("INT4 mode requires K % 256 == 0.")

    torch.manual_seed(int(args.seed))
    torch.set_num_threads(int(args.torch_threads))

    accel_ptr = accel_ip.xmmult_mixed_device_init(args.pci)
    linear = torch.nn.Linear(args.k, args.n, bias=True).cpu().float().eval()
    x_cpu = torch.randn(args.m, args.k, dtype=torch.float32, device="cpu").contiguous()

    fpga_linear = _build_fpga_linear(accel_ptr, linear, mode_id, use_bslot=use_bslot)
    cache_status = fpga_linear.get_cache_status()
    bcache_stats = fpga_tool.get_device_bcache_stats(accel_ptr)

    torch_stats = None
    if args.compare_torch:
        torch_stats = _torch_linear_baseline(linear, x_cpu, warmup=args.warmup, repeat=args.repeat)

    with torch.no_grad():
        sw_ref = linear(x_cpu)
        for _ in range(max(int(args.warmup), 0)):
            _run_profile_once(accel_ptr, fpga_linear, x_cpu, pack_weight_each_run=args.pack_weight_each_run)

        stage_samples = {
            "pack_input_ms": [],
            "pack_weight_ms": [],
            "execute_wall_ms": [],
            "dequant_ms": [],
            "bias_ms": [],
            "total_wall_ms": [],
            "driver_last_total_ms": [],
            "driver_last_copy_a_ms": [],
            "driver_last_copy_b_ms": [],
            "driver_last_wait_idle_ms": [],
            "driver_last_program_regs_ms": [],
            "driver_last_kernel_wait_ms": [],
            "driver_last_copy_c_ms": [],
        }
        max_abs_err = 0.0

        for _ in range(max(int(args.repeat), 1)):
            result = _run_profile_once(accel_ptr, fpga_linear, x_cpu, pack_weight_each_run=args.pack_weight_each_run)
            max_abs_err = max(max_abs_err, float(torch.max(torch.abs(sw_ref - result["output"])).item()))

            stage_samples["pack_input_ms"].append(result["pack_input_ms"])
            stage_samples["pack_weight_ms"].append(result["pack_weight_ms"])
            stage_samples["execute_wall_ms"].append(result["execute_wall_ms"])
            stage_samples["dequant_ms"].append(result["dequant_ms"])
            stage_samples["bias_ms"].append(result["bias_ms"])
            stage_samples["total_wall_ms"].append(result["total_wall_ms"])

            driver_stats = result["driver_stats"]
            stage_samples["driver_last_total_ms"].append(float(driver_stats.get("last_total_ms", 0.0)))
            stage_samples["driver_last_copy_a_ms"].append(float(driver_stats.get("last_copy_a_ms", 0.0)))
            stage_samples["driver_last_copy_b_ms"].append(float(driver_stats.get("last_copy_b_ms", 0.0)))
            stage_samples["driver_last_wait_idle_ms"].append(float(driver_stats.get("last_wait_idle_ms", 0.0)))
            stage_samples["driver_last_program_regs_ms"].append(float(driver_stats.get("last_program_regs_ms", 0.0)))
            stage_samples["driver_last_kernel_wait_ms"].append(float(driver_stats.get("last_kernel_wait_ms", 0.0)))
            stage_samples["driver_last_copy_c_ms"].append(float(driver_stats.get("last_copy_c_ms", 0.0)))

    macs = int(args.m) * int(args.n) * int(args.k)
    gmacs = macs / 1e9
    total_ms = _summary(stage_samples["total_wall_ms"])["mean"]
    driver_kernel_ms = _summary(stage_samples["driver_last_kernel_wait_ms"])["mean"]
    effective_gmacs_total = gmacs / (total_ms / 1000.0) if total_ms > 0 else 0.0
    effective_gmacs_kernel = gmacs / (driver_kernel_ms / 1000.0) if driver_kernel_ms > 0 else 0.0

    print("============== FPGA Linear Profile ==============")
    print(
        f"shape=MxKxN={args.m}x{args.k}x{args.n}, "
        f"mode={MODE_ID_TO_NAME[mode_id]}, warmup={args.warmup}, repeat={args.repeat}"
    )
    print(
        f"use_bslot={use_bslot}, pack_weight_each_run={bool(args.pack_weight_each_run)}, "
        f"torch_threads={args.torch_threads}, seed={args.seed}"
    )
    print(f"macs={macs} ({gmacs:.6f} GMAC)")
    print(f"cache_status={cache_status}")
    if bcache_stats is not None:
        print(f"device_bcache_stats={bcache_stats}")
    if torch_stats is not None:
        print(_format_summary("torch_linear", torch_stats))

    print(_format_summary("total_wall", _summary(stage_samples["total_wall_ms"])))
    print(_format_summary("pack_input", _summary(stage_samples["pack_input_ms"])))
    print(_format_summary("pack_weight", _summary(stage_samples["pack_weight_ms"])))
    print(_format_summary("execute_wall", _summary(stage_samples["execute_wall_ms"])))
    print(_format_summary("dequant", _summary(stage_samples["dequant_ms"])))
    print(_format_summary("bias", _summary(stage_samples["bias_ms"])))

    print("-------------- Driver Breakdown --------------")
    print(_format_summary("driver_total", _summary(stage_samples["driver_last_total_ms"])))
    print(_format_summary("driver_copy_a", _summary(stage_samples["driver_last_copy_a_ms"])))
    print(_format_summary("driver_copy_b", _summary(stage_samples["driver_last_copy_b_ms"])))
    print(_format_summary("driver_wait_idle", _summary(stage_samples["driver_last_wait_idle_ms"])))
    print(_format_summary("driver_program_regs", _summary(stage_samples["driver_last_program_regs_ms"])))
    print(_format_summary("driver_kernel_wait", _summary(stage_samples["driver_last_kernel_wait_ms"])))
    print(_format_summary("driver_copy_c", _summary(stage_samples["driver_last_copy_c_ms"])))

    print("-------------- Throughput --------------")
    print(f"effective_total={effective_gmacs_total:.3f} GMAC/s")
    print(f"effective_kernel_wait={effective_gmacs_kernel:.3f} GMAC/s")
    print(f"max_abs_error_vs_torch={max_abs_err:.6f}")


if __name__ == "__main__":
    main()
