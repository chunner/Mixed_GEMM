import argparse
import time

import numpy as np
# import accel_ip
try:
    import torch
except ImportError:
    torch = None


MODE_FP16 = 0
MODE_INT8 = 1
MODE_INT4 = 2


def run_torch_linear(a_np: np.ndarray, b_np: np.ndarray, input_kind: str):
    if torch is None:
        return None, None

    # linear: y = x @ W^T, so W should be B^T where B is KxN
    if input_kind == "numpy":
        x = torch.from_numpy(np.ascontiguousarray(a_np.astype(np.float32, copy=False)))
        w = torch.from_numpy(np.ascontiguousarray(b_np.T.astype(np.float32, copy=False)))
    else:
        x = torch.tensor(a_np, dtype=torch.float32)
        w = torch.tensor(b_np.T, dtype=torch.float32)

    linear = torch.nn.Linear(in_features=x.shape[1], out_features=w.shape[0], bias=False)
    with torch.no_grad():
        linear.weight.copy_(w)
        _ = linear(x)  # warmup
        t0 = time.perf_counter()
        y = linear(x)
        torch_ms = (time.perf_counter() - t0) * 1000.0
    return y.detach().cpu().numpy(), torch_ms


def execute_mixed(accel, a_ptr, b_ptr, c_ptr, m, n, k, mode, a_size, b_size, c_size):
    # Compatible with both bindings:
    # 1) with updateA:  (..., mode, updateA, A_size, B_size, C_size)
    # 2) without updateA: (..., mode, A_size, B_size, C_size)
    pass
    # try:
    #     return accel_ip.xmmult_mixed_execute(
    #         accel,
    #         a_ptr,
    #         b_ptr,
    #         c_ptr,
    #         m,
    #         n,
    #         k,
    #         mode,
    #         1,
    #         a_size,
    #         b_size,
    #         c_size,
    #     )
    # except TypeError:
    #     return accel_ip.xmmult_mixed_execute(
    #         accel,
    #         a_ptr,
    #         b_ptr,
    #         c_ptr,
    #         m,
    #         n,
    #         k,
    #         mode,
    #         a_size,
    #         b_size,
    #         c_size,
    #     )


def pack_int8_a(a_int8: np.ndarray) -> np.ndarray:
    m, k = a_int8.shape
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


def pack_int8_bt(b_int8: np.ndarray) -> np.ndarray:
    k, n = b_int8.shape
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


def pack_int4_a(a_int4: np.ndarray) -> np.ndarray:
    m, k = a_int4.shape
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


def pack_int4_bt(b_int4: np.ndarray) -> np.ndarray:
    k, n = b_int4.shape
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


def pack_fp16_a(a_fp16: np.ndarray) -> np.ndarray:
    m, k = a_fp16.shape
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


def pack_fp16_bt(b_fp16: np.ndarray) -> np.ndarray:
    k, n = b_fp16.shape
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


def run_int8(accel, m: int, n: int, k: int, torch_input_kind: str):
    a = np.random.randint(-128, 128, size=(m, k), dtype=np.int16).astype(np.int8)
    b = np.random.randint(-128, 128, size=(k, n), dtype=np.int16).astype(np.int8)

    t0 = time.perf_counter()
    c_sw = a.astype(np.int32) @ b.astype(np.int32)
    sw_ms = (time.perf_counter() - t0) * 1000.0
    c_torch, torch_ms = run_torch_linear(a, b, torch_input_kind)

    a_packed = pack_int8_a(a)
    bt_packed = pack_int8_bt(b)
    c_hw = np.zeros((m, n), dtype=np.int32, order="C")

    t0 = time.perf_counter()
    execute_mixed(
        accel,
        a_packed.ctypes.data,
        bt_packed.ctypes.data,
        c_hw.ctypes.data,
        m,
        n,
        k,
        MODE_INT8,
        a_packed.nbytes,
        bt_packed.nbytes,
        c_hw.nbytes,
    )
    hw_ms = (time.perf_counter() - t0) * 1000.0

    ok = np.array_equal(c_sw, c_hw)
    err = 0.0 if ok else float(np.max(np.abs(c_sw - c_hw)))
    torch_err = None if c_torch is None else float(np.max(np.abs(c_sw.astype(np.float32) - c_torch)))
    return ok, sw_ms, torch_ms, hw_ms, err, torch_err


def run_int4(accel, m: int, n: int, k: int, torch_input_kind: str):
    a = np.random.randint(-8, 8, size=(m, k), dtype=np.int16).astype(np.int8)
    b = np.random.randint(-8, 8, size=(k, n), dtype=np.int16).astype(np.int8)

    t0 = time.perf_counter()
    c_sw = a.astype(np.int32) @ b.astype(np.int32)
    sw_ms = (time.perf_counter() - t0) * 1000.0
    c_torch, torch_ms = run_torch_linear(a, b, torch_input_kind)

    a_packed = pack_int4_a(a)
    bt_packed = pack_int4_bt(b)
    c_hw = np.zeros((m, n), dtype=np.int32, order="C")

    t0 = time.perf_counter()
    execute_mixed(
        accel,
        a_packed.ctypes.data,
        bt_packed.ctypes.data,
        c_hw.ctypes.data,
        m,
        n,
        k,
        MODE_INT4,
        a_packed.nbytes,
        bt_packed.nbytes,
        c_hw.nbytes,
    )
    hw_ms = (time.perf_counter() - t0) * 1000.0

    ok = np.array_equal(c_sw, c_hw)
    err = 0.0 if ok else float(np.max(np.abs(c_sw - c_hw)))
    torch_err = None if c_torch is None else float(np.max(np.abs(c_sw.astype(np.float32) - c_torch)))
    return ok, sw_ms, torch_ms, hw_ms, err, torch_err


def run_fp16(accel, m: int, n: int, k: int, torch_input_kind: str):
    a = (np.random.rand(m, k).astype(np.float32) * 2.0 - 1.0).astype(np.float16)
    b = (np.random.rand(k, n).astype(np.float32) * 2.0 - 1.0).astype(np.float16)

    t0 = time.perf_counter()
    c_sw = a.astype(np.float32) @ b.astype(np.float32)
    sw_ms = (time.perf_counter() - t0) * 1000.0
    c_torch, torch_ms = run_torch_linear(a, b, torch_input_kind)

    a_packed = pack_fp16_a(a)
    bt_packed = pack_fp16_bt(b)
    c_hw = np.zeros((m, n), dtype=np.float32, order="C")

    t0 = time.perf_counter()
    execute_mixed(
        accel,
        a_packed.ctypes.data,
        bt_packed.ctypes.data,
        c_hw.ctypes.data,
        m,
        n,
        k,
        MODE_FP16,
        a_packed.nbytes,
        bt_packed.nbytes,
        c_hw.nbytes,
    )
    hw_ms = (time.perf_counter() - t0) * 1000.0

    max_err = float(np.max(np.abs(c_sw - c_hw)))
    ok = max_err <= 1e-2
    torch_err = None if c_torch is None else float(np.max(np.abs(c_sw - c_torch)))
    return ok, sw_ms, torch_ms, hw_ms, max_err, torch_err


def print_result(name: str, ok: bool, sw_ms: float, torch_ms, hw_ms: float, err: float, torch_err):
    speedup_np_hw = (sw_ms / hw_ms) if hw_ms > 0 else 0.0
    msg = (
        f"[{name}] {'PASS' if ok else 'FAIL'} | "
        f"NumPy={sw_ms:.3f} ms | "
    )
    if torch_ms is not None:
        speedup_torch_hw = (torch_ms / hw_ms) if hw_ms > 0 else 0.0
        msg += f"TorchLinear={torch_ms:.3f} ms | "
        msg += f"Torch/HW={speedup_torch_hw:.3f}x | "
    else:
        msg += "TorchLinear=N/A | "
    msg += f"HW={hw_ms:.3f} ms | NumPy/HW={speedup_np_hw:.3f}x | MaxErr={err:.6f}"
    if torch_err is not None:
        msg += f" | TorchErr={torch_err:.6f}"
    print(msg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pci", default="0000:d8:00.0", help="PCIe address")
    parser.add_argument("--m", type=int, default=64)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument(
        "--mode",
        choices=["int8", "int4", "fp16", "all"],
        default="all",
        help="Test mode",
    )
    parser.add_argument(
        "--torch-input",
        choices=["tensor", "numpy"],
        default="tensor",
        help="Input source for PyTorch linear baseline",
    )
    args = parser.parse_args()

    if args.n % 32 != 0:
        raise ValueError("N must be multiple of 32 for kernel_gemm.")
    if args.k % 256 != 0:
        raise ValueError("K must be multiple of 256 to satisfy INT4 constraints.")

    np.random.seed(42)
    # accel = accel_ip.xmmult_mixed_device_init(args.pci)
    accel = None  # Placeholder since accel_ip is not actually imported

    print(
        f"PCI={args.pci}, M={args.m}, N={args.n}, K={args.k}, "
        f"mode={args.mode}, torch_input={args.torch_input}"
    )
    if torch is None:
        print("Warning: torch not installed, TorchLinear baseline is skipped.")

    torch.set_num_threads(1)
    fail = 0
    if args.mode in ("int8", "all"):
        ok, sw, torch_t, hw, err, torch_err = run_int8(accel, args.m, args.n, args.k, args.torch_input)
        print_result("INT8", ok, sw, torch_t, hw, err, torch_err)
        fail += 0 if ok else 1
    if args.mode in ("int4", "all"):
        ok, sw, torch_t, hw, err, torch_err = run_int4(accel, args.m, args.n, args.k, args.torch_input)
        print_result("INT4", ok, sw, torch_t, hw, err, torch_err)
        fail += 0 if ok else 1
    if args.mode in ("fp16", "all"):
        ok, sw, torch_t, hw, err, torch_err = run_fp16(accel, args.m, args.n, args.k, args.torch_input)
        print_result("FP16", ok, sw, torch_t, hw, err, torch_err)
        fail += 0 if ok else 1

    if fail == 0:
        print("ALL TESTS PASSED.")
    else:
        print(f"TOTAL FAILURES: {fail}")


if __name__ == "__main__":
    main()
