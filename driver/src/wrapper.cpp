#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cstdint>
#include <stdexcept>
#include <driver/xmmult_accel.h>
#include <driver/xmmult_mixed.h>
namespace py = pybind11;

extern "C" {
    XMmult_accel *xmmult_accel_device_init(const char *pci_addr, float dsize_in, float dsize_out);
    int xmmult_accel_execute(XMmult_accel *InstancePtr, const uintptr_t A, const uintptr_t B, uintptr_t C,
        int N, int K, int M, int updateA, float dsize_in, float dsize_out, uint64_t device_offset);
    XMmult_mixed *xmmult_mixed_device_init(const char *pci_addr);
    int xmmult_mixed_execute(XMmult_mixed *InstancePtr, const uintptr_t A, const uintptr_t B, uintptr_t C,
        const int M, const int N, const int K, const int mode,
        const size_t A_size, const size_t B_size, const size_t C_size);
}

int say_hello() {
    printf("Hello from C++!\n");
    return 42; // Just a placeholder function
}

static inline void require_2d(const py::buffer_info &info, const char *name) {
    if (info.ndim != 2) {
        throw std::runtime_error(std::string(name) + " must be a 2D array");
    }
}

py::array_t<uint32_t> pack_int8_a(py::array_t<int8_t, py::array::c_style | py::array::forcecast> a) {
    py::buffer_info in = a.request();
    require_2d(in, "A");

    const ssize_t m = in.shape[0];
    const ssize_t k = in.shape[1];
    if ((k % 4) != 0) {
        throw std::runtime_error("INT8 A packing requires k % 4 == 0");
    }

    py::array_t<uint32_t> out((m * k + 3) / 4);
    py::buffer_info out_info = out.request();

    const int8_t *src = static_cast<const int8_t *>(in.ptr);
    uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);

    {
        py::gil_scoped_release release;
        ssize_t idx = 0;
        for (ssize_t i = 0; i < m; ++i) {
            for (ssize_t kw = 0; kw < k / 4; ++kw) {
                uint32_t word = 0;
                const ssize_t base = i * k + kw * 4;
                for (ssize_t p = 0; p < 4; ++p) {
                    uint32_t v = static_cast<uint8_t>(src[base + p]);
                    word |= (v << (8 * p));
                }
                dst[idx++] = word;
            }
        }
    }
    return out;
}

py::array_t<uint32_t> pack_int8_bt(py::array_t<int8_t, py::array::c_style | py::array::forcecast> b) {
    py::buffer_info in = b.request();
    require_2d(in, "B");

    const ssize_t k = in.shape[0];
    const ssize_t n = in.shape[1];
    if ((k % 4) != 0) {
        throw std::runtime_error("INT8 BT packing requires k % 4 == 0");
    }

    py::array_t<uint32_t> out((k * n + 3) / 4);
    py::buffer_info out_info = out.request();

    const int8_t *src = static_cast<const int8_t *>(in.ptr);
    uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);

    {
        py::gil_scoped_release release;
        ssize_t idx = 0;
        for (ssize_t j = 0; j < n; ++j) {
            for (ssize_t kw = 0; kw < k / 4; ++kw) {
                uint32_t word = 0;
                const ssize_t base = kw * 4;
                for (ssize_t p = 0; p < 4; ++p) {
                    const ssize_t row = base + p;
                    uint32_t v = static_cast<uint8_t>(src[row * n + j]);
                    word |= (v << (8 * p));
                }
                dst[idx++] = word;
            }
        }
    }
    return out;
}

py::array_t<uint32_t> pack_int4_a(py::array_t<int8_t, py::array::c_style | py::array::forcecast> a) {
    py::buffer_info in = a.request();
    require_2d(in, "A");

    const ssize_t m = in.shape[0];
    const ssize_t k = in.shape[1];
    if ((k % 8) != 0) {
        throw std::runtime_error("INT4 A packing requires k % 8 == 0");
    }

    py::array_t<uint32_t> out((m * k + 7) / 8);
    py::buffer_info out_info = out.request();

    const int8_t *src = static_cast<const int8_t *>(in.ptr);
    uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);

    {
        py::gil_scoped_release release;
        ssize_t idx = 0;
        for (ssize_t i = 0; i < m; ++i) {
            for (ssize_t kw = 0; kw < k / 8; ++kw) {
                uint32_t word = 0;
                const ssize_t base = i * k + kw * 8;
                for (ssize_t p = 0; p < 8; ++p) {
                    uint32_t v = static_cast<uint8_t>(src[base + p]) & 0xF;
                    word |= (v << (4 * p));
                }
                dst[idx++] = word;
            }
        }
    }
    return out;
}

py::array_t<uint32_t> pack_int4_bt(py::array_t<int8_t, py::array::c_style | py::array::forcecast> b) {
    py::buffer_info in = b.request();
    require_2d(in, "B");

    const ssize_t k = in.shape[0];
    const ssize_t n = in.shape[1];
    if ((k % 8) != 0) {
        throw std::runtime_error("INT4 BT packing requires k % 8 == 0");
    }

    py::array_t<uint32_t> out((k * n + 7) / 8);
    py::buffer_info out_info = out.request();

    const int8_t *src = static_cast<const int8_t *>(in.ptr);
    uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);

    {
        py::gil_scoped_release release;
        ssize_t idx = 0;
        for (ssize_t j = 0; j < n; ++j) {
            for (ssize_t kw = 0; kw < k / 8; ++kw) {
                uint32_t word = 0;
                const ssize_t base = kw * 8;
                for (ssize_t p = 0; p < 8; ++p) {
                    const ssize_t row = base + p;
                    uint32_t v = static_cast<uint8_t>(src[row * n + j]) & 0xF;
                    word |= (v << (4 * p));
                }
                dst[idx++] = word;
            }
        }
    }
    return out;
}

static py::array ensure_c_contiguous_array(py::array src, const char *name) {
    py::buffer_info info = src.request();
    require_2d(info, name);
    if (info.itemsize != 2) {
        throw std::runtime_error(std::string(name) + " must have 2-byte elements for FP16 packing");
    }
    return py::array::ensure(src, py::array::c_style);
}

py::array_t<uint32_t> pack_fp16_a(py::array a) {
    py::array arr = ensure_c_contiguous_array(a, "A");
    py::buffer_info in = arr.request();

    const ssize_t m = in.shape[0];
    const ssize_t k = in.shape[1];
    if ((k % 2) != 0) {
        throw std::runtime_error("FP16 A packing requires k % 2 == 0");
    }

    py::array_t<uint32_t> out((m * k + 1) / 2);
    py::buffer_info out_info = out.request();

    const uint16_t *src = static_cast<const uint16_t *>(in.ptr);
    uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);

    {
        py::gil_scoped_release release;
        ssize_t idx = 0;
        for (ssize_t i = 0; i < m; ++i) {
            for (ssize_t kw = 0; kw < k / 2; ++kw) {
                const ssize_t base = i * k + kw * 2;
                uint32_t lo = static_cast<uint32_t>(src[base]);
                uint32_t hi = static_cast<uint32_t>(src[base + 1]);
                dst[idx++] = lo | (hi << 16);
            }
        }
    }
    return out;
}

py::array_t<uint32_t> pack_fp16_bt(py::array b) {
    py::array arr = ensure_c_contiguous_array(b, "B");
    py::buffer_info in = arr.request();

    const ssize_t k = in.shape[0];
    const ssize_t n = in.shape[1];
    if ((k % 2) != 0) {
        throw std::runtime_error("FP16 BT packing requires k % 2 == 0");
    }

    py::array_t<uint32_t> out((k * n + 1) / 2);
    py::buffer_info out_info = out.request();

    const uint16_t *src = static_cast<const uint16_t *>(in.ptr);
    uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);

    {
        py::gil_scoped_release release;
        ssize_t idx = 0;
        for (ssize_t j = 0; j < n; ++j) {
            for (ssize_t kw = 0; kw < k / 2; ++kw) {
                const ssize_t row0 = kw * 2;
                const ssize_t row1 = row0 + 1;
                uint32_t lo = static_cast<uint32_t>(src[row0 * n + j]);
                uint32_t hi = static_cast<uint32_t>(src[row1 * n + j]);
                dst[idx++] = lo | (hi << 16);
            }
        }
    }
    return out;
}

PYBIND11_MODULE(accel_ip, m) {
    py::class_<XMmult_accel>(m, "XMmult_accel");
    py::class_<XMmult_mixed>(m, "XMmult_mixed");

    m.def("say_hello", &say_hello, "Say hello");
    m.def("xmmult_accel_device_init", &xmmult_accel_device_init,
        "Initialize XMmult_accel device",
        py::return_value_policy::reference);
    m.def("xmmult_accel_execute", &xmmult_accel_execute, "Execute XMmult_accel operation");
    m.def("xmmult_mixed_device_init", &xmmult_mixed_device_init,
        "Initialize XMmult_mixed device",
        py::return_value_policy::reference);
    m.def("xmmult_mixed_execute", &xmmult_mixed_execute, "Execute XMmult_mixed operation");
    m.def("pack_int8_a", &pack_int8_a, "Pack INT8 matrix A(m, k) to uint32 words");
    m.def("pack_int8_bt", &pack_int8_bt, "Pack INT8 matrix B(k, n) in BT layout to uint32 words");
    m.def("pack_int4_a", &pack_int4_a, "Pack INT4 matrix A(m, k) to uint32 words");
    m.def("pack_int4_bt", &pack_int4_bt, "Pack INT4 matrix B(k, n) in BT layout to uint32 words");
    m.def("pack_fp16_a", &pack_fp16_a, "Pack FP16 matrix A(m, k) to uint32 words");
    m.def("pack_fp16_bt", &pack_fp16_bt, "Pack FP16 matrix B(k, n) in BT layout to uint32 words");
}
