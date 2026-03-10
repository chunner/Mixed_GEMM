#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cstdint>
#include <cmath>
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
    int xmmult_mixed_bcache_reset(XMmult_mixed *InstancePtr);
    int xmmult_mixed_bcache_alloc_slot(XMmult_mixed *InstancePtr, const size_t B_size, const size_t align);
    int xmmult_mixed_bcache_load_slot(XMmult_mixed *InstancePtr, const int slot_id, const uintptr_t B, const size_t B_size);
    int xmmult_mixed_execute_bslot(XMmult_mixed *InstancePtr, const uintptr_t A, const int slot_id, uintptr_t C,
        const int M, const int N, const int K, const int mode,
        const size_t A_size, const size_t C_size);
    void xmmult_mixed_profile_reset(XMmult_mixed *InstancePtr);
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

static inline uint16_t float_to_half_bits(float f) {
    union {
        float f;
        uint32_t u;
    } v{};
    v.f = f;

    uint32_t sign = (v.u >> 16) & 0x8000u;
    uint32_t exp = (v.u >> 23) & 0xFFu;
    uint32_t mant = v.u & 0x7FFFFFu;

    if (exp == 255) {  // Inf / NaN
        if (mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u);  // canonical qNaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    int32_t exp_unbiased = static_cast<int32_t>(exp) - 127;
    int32_t half_exp = exp_unbiased + 15;

    if (half_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> inf
    }

    if (half_exp <= 0) {
        if (half_exp < -10) {
            return static_cast<uint16_t>(sign);  // underflow -> signed zero
        }
        mant |= 0x00800000u;  // restore implicit leading 1
        int shift = 14 - half_exp;
        uint32_t half_mant = mant >> shift;
        // round to nearest even
        uint32_t round_bit = 1u << (shift - 1);
        if ((mant & round_bit) && ((mant & (round_bit - 1)) || (half_mant & 1u))) {
            half_mant += 1u;
        }
        return static_cast<uint16_t>(sign | (half_mant & 0x03FFu));
    }

    uint32_t half_mant = mant >> 13;
    // round to nearest even
    if ((mant & 0x00001000u) && ((mant & 0x00001FFFu) != 0x00001000u || (half_mant & 1u))) {
        half_mant += 1u;
        if (half_mant == 0x0400u) {  // mantissa overflow
            half_mant = 0;
            half_exp += 1;
            if (half_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(half_exp) << 10) | (half_mant & 0x03FFu));
}

static inline int8_t clamp_i8_round(float x) {
    int q = static_cast<int>(std::lrintf(x));
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    return static_cast<int8_t>(q);
}

static inline int8_t clamp_i4_round(float x) {
    int q = static_cast<int>(std::lrintf(x));
    if (q > 7) q = 7;
    if (q < -8) q = -8;
    return static_cast<int8_t>(q);
}

py::tuple quantize_pack_a(py::array_t<float, py::array::c_style | py::array::forcecast> a, int mode) {
    py::buffer_info in = a.request();
    require_2d(in, "A");

    const ssize_t m = in.shape[0];
    const ssize_t k = in.shape[1];
    const float *src = static_cast<const float *>(in.ptr);

    float scale = 1.0f;
    ssize_t words = 0;

    if (mode == 0) {
        if ((k % 2) != 0) throw std::runtime_error("FP16 A packing requires k % 2 == 0");
        words = (m * k + 1) / 2;
        py::array_t<uint32_t> out(words);
        py::buffer_info out_info = out.request();
        uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);
        {
            py::gil_scoped_release release;
            ssize_t idx = 0;
            for (ssize_t i = 0; i < m; ++i) {
                for (ssize_t kw = 0; kw < k / 2; ++kw) {
                    ssize_t base = i * k + kw * 2;
                    uint32_t lo = float_to_half_bits(src[base]);
                    uint32_t hi = float_to_half_bits(src[base + 1]);
                    dst[idx++] = lo | (hi << 16);
                }
            }
        }
        return py::make_tuple(out, scale);
    }

    if (mode == 1) {
        if ((k % 4) != 0) throw std::runtime_error("INT8 A packing requires k % 4 == 0");
        words = (m * k + 3) / 4;
        {
            py::gil_scoped_release release;
            float abs_max = 0.0f;
            for (ssize_t i = 0; i < m * k; ++i) {
                float v = std::fabs(src[i]);
                if (v > abs_max) abs_max = v;
            }
            scale = (abs_max == 0.0f) ? 1.0f : (127.0f / abs_max);
        }
        py::array_t<uint32_t> out(words);
        py::buffer_info out_info = out.request();
        uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);
        {
            py::gil_scoped_release release;
            ssize_t idx = 0;
            for (ssize_t i = 0; i < m; ++i) {
                for (ssize_t kw = 0; kw < k / 4; ++kw) {
                    uint32_t word = 0;
                    ssize_t base = i * k + kw * 4;
                    for (ssize_t p = 0; p < 4; ++p) {
                        uint32_t v = static_cast<uint8_t>(clamp_i8_round(src[base + p] * scale));
                        word |= (v << (8 * p));
                    }
                    dst[idx++] = word;
                }
            }
        }
        return py::make_tuple(out, scale);
    }

    if (mode == 2) {
        if ((k % 8) != 0) throw std::runtime_error("INT4 A packing requires k % 8 == 0");
        words = (m * k + 7) / 8;
        {
            py::gil_scoped_release release;
            float abs_max = 0.0f;
            for (ssize_t i = 0; i < m * k; ++i) {
                float v = std::fabs(src[i]);
                if (v > abs_max) abs_max = v;
            }
            scale = (abs_max == 0.0f) ? 1.0f : (7.0f / abs_max);
        }
        py::array_t<uint32_t> out(words);
        py::buffer_info out_info = out.request();
        uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);
        {
            py::gil_scoped_release release;
            ssize_t idx = 0;
            for (ssize_t i = 0; i < m; ++i) {
                for (ssize_t kw = 0; kw < k / 8; ++kw) {
                    uint32_t word = 0;
                    ssize_t base = i * k + kw * 8;
                    for (ssize_t p = 0; p < 8; ++p) {
                        uint32_t v = static_cast<uint8_t>(clamp_i4_round(src[base + p] * scale)) & 0xFu;
                        word |= (v << (4 * p));
                    }
                    dst[idx++] = word;
                }
            }
        }
        return py::make_tuple(out, scale);
    }

    throw std::runtime_error("quantize_pack_a supports only mode 0(FP16),1(INT8),2(INT4)");
}

py::tuple quantize_pack_a_from_ptr(uintptr_t ptr, ssize_t m, ssize_t k, int mode) {
    if (ptr == 0) {
        throw std::runtime_error("A pointer is null");
    }
    if (m <= 0 || k <= 0) {
        throw std::runtime_error("A shape must be positive");
    }

    py::array_t<float> view(
        {m, k},
        {static_cast<ssize_t>(sizeof(float) * k), static_cast<ssize_t>(sizeof(float))},
        reinterpret_cast<const float *>(ptr),
        py::none()
    );
    return quantize_pack_a(view, mode);
}

py::tuple quantize_pack_a_rowwise(py::array_t<float, py::array::c_style | py::array::forcecast> a, int mode) {
    py::buffer_info in = a.request();
    require_2d(in, "A");

    const ssize_t m = in.shape[0];
    const ssize_t k = in.shape[1];
    const float *src = static_cast<const float *>(in.ptr);

    ssize_t words = 0;

    if (mode == 0) {
        if ((k % 2) != 0) throw std::runtime_error("FP16 A packing requires k % 2 == 0");
        words = (m * k + 1) / 2;
        py::array_t<uint32_t> out(words);
        py::array_t<float> scales(m);
        py::buffer_info out_info = out.request();
        py::buffer_info scales_info = scales.request();
        uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);
        float *scale_dst = static_cast<float *>(scales_info.ptr);
        {
            py::gil_scoped_release release;
            for (ssize_t i = 0; i < m; ++i) {
                scale_dst[i] = 1.0f;
            }
            ssize_t idx = 0;
            for (ssize_t i = 0; i < m; ++i) {
                for (ssize_t kw = 0; kw < k / 2; ++kw) {
                    ssize_t base = i * k + kw * 2;
                    uint32_t lo = float_to_half_bits(src[base]);
                    uint32_t hi = float_to_half_bits(src[base + 1]);
                    dst[idx++] = lo | (hi << 16);
                }
            }
        }
        return py::make_tuple(out, scales);
    }

    if (mode == 1) {
        if ((k % 4) != 0) throw std::runtime_error("INT8 A packing requires k % 4 == 0");
        words = (m * k + 3) / 4;
        py::array_t<uint32_t> out(words);
        py::array_t<float> scales(m);
        py::buffer_info out_info = out.request();
        py::buffer_info scales_info = scales.request();
        uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);
        float *scale_dst = static_cast<float *>(scales_info.ptr);
        {
            py::gil_scoped_release release;
            for (ssize_t i = 0; i < m; ++i) {
                float abs_max = 0.0f;
                const ssize_t row_base = i * k;
                for (ssize_t j = 0; j < k; ++j) {
                    float v = std::fabs(src[row_base + j]);
                    if (v > abs_max) abs_max = v;
                }
                scale_dst[i] = (abs_max == 0.0f) ? 1.0f : (127.0f / abs_max);
            }
            ssize_t idx = 0;
            for (ssize_t i = 0; i < m; ++i) {
                const float row_scale = scale_dst[i];
                for (ssize_t kw = 0; kw < k / 4; ++kw) {
                    uint32_t word = 0;
                    ssize_t base = i * k + kw * 4;
                    for (ssize_t p = 0; p < 4; ++p) {
                        uint32_t v = static_cast<uint8_t>(clamp_i8_round(src[base + p] * row_scale));
                        word |= (v << (8 * p));
                    }
                    dst[idx++] = word;
                }
            }
        }
        return py::make_tuple(out, scales);
    }

    if (mode == 2) {
        if ((k % 8) != 0) throw std::runtime_error("INT4 A packing requires k % 8 == 0");
        words = (m * k + 7) / 8;
        py::array_t<uint32_t> out(words);
        py::array_t<float> scales(m);
        py::buffer_info out_info = out.request();
        py::buffer_info scales_info = scales.request();
        uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);
        float *scale_dst = static_cast<float *>(scales_info.ptr);
        {
            py::gil_scoped_release release;
            for (ssize_t i = 0; i < m; ++i) {
                float abs_max = 0.0f;
                const ssize_t row_base = i * k;
                for (ssize_t j = 0; j < k; ++j) {
                    float v = std::fabs(src[row_base + j]);
                    if (v > abs_max) abs_max = v;
                }
                scale_dst[i] = (abs_max == 0.0f) ? 1.0f : (7.0f / abs_max);
            }
            ssize_t idx = 0;
            for (ssize_t i = 0; i < m; ++i) {
                const float row_scale = scale_dst[i];
                for (ssize_t kw = 0; kw < k / 8; ++kw) {
                    uint32_t word = 0;
                    ssize_t base = i * k + kw * 8;
                    for (ssize_t p = 0; p < 8; ++p) {
                        uint32_t v = static_cast<uint8_t>(clamp_i4_round(src[base + p] * row_scale)) & 0xFu;
                        word |= (v << (4 * p));
                    }
                    dst[idx++] = word;
                }
            }
        }
        return py::make_tuple(out, scales);
    }

    throw std::runtime_error("quantize_pack_a_rowwise supports only mode 0(FP16),1(INT8),2(INT4)");
}

py::tuple quantize_pack_a_rowwise_from_ptr(uintptr_t ptr, ssize_t m, ssize_t k, int mode) {
    if (ptr == 0) {
        throw std::runtime_error("A pointer is null");
    }
    if (m <= 0 || k <= 0) {
        throw std::runtime_error("A shape must be positive");
    }

    py::array_t<float> view(
        {m, k},
        {static_cast<ssize_t>(sizeof(float) * k), static_cast<ssize_t>(sizeof(float))},
        reinterpret_cast<const float *>(ptr),
        py::none()
    );
    return quantize_pack_a_rowwise(view, mode);
}

py::tuple quantize_pack_bt(py::array_t<float, py::array::c_style | py::array::forcecast> b, int mode) {
    py::buffer_info in = b.request();
    require_2d(in, "B");

    const ssize_t k = in.shape[0];
    const ssize_t n = in.shape[1];
    const float *src = static_cast<const float *>(in.ptr);

    float scale = 1.0f;
    ssize_t words = 0;

    if (mode == 0) {
        if ((k % 2) != 0) throw std::runtime_error("FP16 BT packing requires k % 2 == 0");
        words = (k * n + 1) / 2;
        py::array_t<uint32_t> out(words);
        py::buffer_info out_info = out.request();
        uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);
        {
            py::gil_scoped_release release;
            ssize_t idx = 0;
            for (ssize_t j = 0; j < n; ++j) {
                for (ssize_t kw = 0; kw < k / 2; ++kw) {
                    ssize_t row0 = kw * 2;
                    ssize_t row1 = row0 + 1;
                    uint32_t lo = float_to_half_bits(src[row0 * n + j]);
                    uint32_t hi = float_to_half_bits(src[row1 * n + j]);
                    dst[idx++] = lo | (hi << 16);
                }
            }
        }
        return py::make_tuple(out, scale);
    }

    if (mode == 1) {
        if ((k % 4) != 0) throw std::runtime_error("INT8 BT packing requires k % 4 == 0");
        words = (k * n + 3) / 4;
        {
            py::gil_scoped_release release;
            float abs_max = 0.0f;
            for (ssize_t i = 0; i < k * n; ++i) {
                float v = std::fabs(src[i]);
                if (v > abs_max) abs_max = v;
            }
            scale = (abs_max == 0.0f) ? 1.0f : (127.0f / abs_max);
        }
        py::array_t<uint32_t> out(words);
        py::buffer_info out_info = out.request();
        uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);
        {
            py::gil_scoped_release release;
            ssize_t idx = 0;
            for (ssize_t j = 0; j < n; ++j) {
                for (ssize_t kw = 0; kw < k / 4; ++kw) {
                    uint32_t word = 0;
                    ssize_t base = kw * 4;
                    for (ssize_t p = 0; p < 4; ++p) {
                        ssize_t row = base + p;
                        uint32_t v = static_cast<uint8_t>(clamp_i8_round(src[row * n + j] * scale));
                        word |= (v << (8 * p));
                    }
                    dst[idx++] = word;
                }
            }
        }
        return py::make_tuple(out, scale);
    }

    if (mode == 2) {
        if ((k % 8) != 0) throw std::runtime_error("INT4 BT packing requires k % 8 == 0");
        words = (k * n + 7) / 8;
        {
            py::gil_scoped_release release;
            float abs_max = 0.0f;
            for (ssize_t i = 0; i < k * n; ++i) {
                float v = std::fabs(src[i]);
                if (v > abs_max) abs_max = v;
            }
            scale = (abs_max == 0.0f) ? 1.0f : (7.0f / abs_max);
        }
        py::array_t<uint32_t> out(words);
        py::buffer_info out_info = out.request();
        uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);
        {
            py::gil_scoped_release release;
            ssize_t idx = 0;
            for (ssize_t j = 0; j < n; ++j) {
                for (ssize_t kw = 0; kw < k / 8; ++kw) {
                    uint32_t word = 0;
                    ssize_t base = kw * 8;
                    for (ssize_t p = 0; p < 8; ++p) {
                        ssize_t row = base + p;
                        uint32_t v = static_cast<uint8_t>(clamp_i4_round(src[row * n + j] * scale)) & 0xFu;
                        word |= (v << (4 * p));
                    }
                    dst[idx++] = word;
                }
            }
        }
        return py::make_tuple(out, scale);
    }

    throw std::runtime_error("quantize_pack_bt supports only mode 0(FP16),1(INT8),2(INT4)");
}

py::tuple quantize_pack_bt_from_ptr(uintptr_t ptr, ssize_t k, ssize_t n, int mode) {
    if (ptr == 0) {
        throw std::runtime_error("B pointer is null");
    }
    if (k <= 0 || n <= 0) {
        throw std::runtime_error("B shape must be positive");
    }

    py::array_t<float> view(
        {k, n},
        {static_cast<ssize_t>(sizeof(float) * n), static_cast<ssize_t>(sizeof(float))},
        reinterpret_cast<const float *>(ptr),
        py::none()
    );
    return quantize_pack_bt(view, mode);
}

py::tuple quantize_pack_bt_colwise(py::array_t<float, py::array::c_style | py::array::forcecast> b, int mode) {
    py::buffer_info in = b.request();
    require_2d(in, "B");

    const ssize_t k = in.shape[0];
    const ssize_t n = in.shape[1];
    const float *src = static_cast<const float *>(in.ptr);

    ssize_t words = 0;

    if (mode == 0) {
        if ((k % 2) != 0) throw std::runtime_error("FP16 BT packing requires k % 2 == 0");
        words = (k * n + 1) / 2;
        py::array_t<uint32_t> out(words);
        py::array_t<float> scales(n);
        py::buffer_info out_info = out.request();
        py::buffer_info scales_info = scales.request();
        uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);
        float *scale_dst = static_cast<float *>(scales_info.ptr);
        {
            py::gil_scoped_release release;
            for (ssize_t j = 0; j < n; ++j) {
                scale_dst[j] = 1.0f;
            }
            ssize_t idx = 0;
            for (ssize_t j = 0; j < n; ++j) {
                for (ssize_t kw = 0; kw < k / 2; ++kw) {
                    ssize_t row0 = kw * 2;
                    ssize_t row1 = row0 + 1;
                    uint32_t lo = float_to_half_bits(src[row0 * n + j]);
                    uint32_t hi = float_to_half_bits(src[row1 * n + j]);
                    dst[idx++] = lo | (hi << 16);
                }
            }
        }
        return py::make_tuple(out, scales);
    }

    if (mode == 1) {
        if ((k % 4) != 0) throw std::runtime_error("INT8 BT packing requires k % 4 == 0");
        words = (k * n + 3) / 4;
        py::array_t<uint32_t> out(words);
        py::array_t<float> scales(n);
        py::buffer_info out_info = out.request();
        py::buffer_info scales_info = scales.request();
        uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);
        float *scale_dst = static_cast<float *>(scales_info.ptr);
        {
            py::gil_scoped_release release;
            for (ssize_t j = 0; j < n; ++j) {
                float abs_max = 0.0f;
                for (ssize_t i = 0; i < k; ++i) {
                    float v = std::fabs(src[i * n + j]);
                    if (v > abs_max) abs_max = v;
                }
                scale_dst[j] = (abs_max == 0.0f) ? 1.0f : (127.0f / abs_max);
            }
            ssize_t idx = 0;
            for (ssize_t j = 0; j < n; ++j) {
                const float col_scale = scale_dst[j];
                for (ssize_t kw = 0; kw < k / 4; ++kw) {
                    uint32_t word = 0;
                    ssize_t base = kw * 4;
                    for (ssize_t p = 0; p < 4; ++p) {
                        ssize_t row = base + p;
                        uint32_t v = static_cast<uint8_t>(clamp_i8_round(src[row * n + j] * col_scale));
                        word |= (v << (8 * p));
                    }
                    dst[idx++] = word;
                }
            }
        }
        return py::make_tuple(out, scales);
    }

    if (mode == 2) {
        if ((k % 8) != 0) throw std::runtime_error("INT4 BT packing requires k % 8 == 0");
        words = (k * n + 7) / 8;
        py::array_t<uint32_t> out(words);
        py::array_t<float> scales(n);
        py::buffer_info out_info = out.request();
        py::buffer_info scales_info = scales.request();
        uint32_t *dst = static_cast<uint32_t *>(out_info.ptr);
        float *scale_dst = static_cast<float *>(scales_info.ptr);
        {
            py::gil_scoped_release release;
            for (ssize_t j = 0; j < n; ++j) {
                float abs_max = 0.0f;
                for (ssize_t i = 0; i < k; ++i) {
                    float v = std::fabs(src[i * n + j]);
                    if (v > abs_max) abs_max = v;
                }
                scale_dst[j] = (abs_max == 0.0f) ? 1.0f : (7.0f / abs_max);
            }
            ssize_t idx = 0;
            for (ssize_t j = 0; j < n; ++j) {
                const float col_scale = scale_dst[j];
                for (ssize_t kw = 0; kw < k / 8; ++kw) {
                    uint32_t word = 0;
                    ssize_t base = kw * 8;
                    for (ssize_t p = 0; p < 8; ++p) {
                        ssize_t row = base + p;
                        uint32_t v = static_cast<uint8_t>(clamp_i4_round(src[row * n + j] * col_scale)) & 0xFu;
                        word |= (v << (4 * p));
                    }
                    dst[idx++] = word;
                }
            }
        }
        return py::make_tuple(out, scales);
    }

    throw std::runtime_error("quantize_pack_bt_colwise supports only mode 0(FP16),1(INT8),2(INT4)");
}

py::tuple quantize_pack_bt_colwise_from_ptr(uintptr_t ptr, ssize_t k, ssize_t n, int mode) {
    if (ptr == 0) {
        throw std::runtime_error("B pointer is null");
    }
    if (k <= 0 || n <= 0) {
        throw std::runtime_error("B shape must be positive");
    }

    py::array_t<float> view(
        {k, n},
        {static_cast<ssize_t>(sizeof(float) * n), static_cast<ssize_t>(sizeof(float))},
        reinterpret_cast<const float *>(ptr),
        py::none()
    );
    return quantize_pack_bt_colwise(view, mode);
}

py::dict xmmult_mixed_bcache_stats(XMmult_mixed *InstancePtr) {
    if (InstancePtr == nullptr) {
        throw std::runtime_error("InstancePtr is null");
    }

    int loaded_slots = 0;
    for (int i = 0; i < InstancePtr->bcache_slot_count; ++i) {
        if (InstancePtr->bcache_slot_loaded[i]) {
            loaded_slots += 1;
        }
    }

    py::dict d;
    d["slots_allocated"] = InstancePtr->bcache_slot_count;
    d["slots_loaded"] = loaded_slots;
    d["used_bytes"] = py::int_(static_cast<unsigned long long>(InstancePtr->bcache_next_offset));
    d["capacity_bytes"] = py::int_(static_cast<unsigned long long>(XMMULT_MIXED_BCACHE_CAPACITY_BYTES));
    d["free_bytes"] = py::int_(static_cast<unsigned long long>(
        XMMULT_MIXED_BCACHE_CAPACITY_BYTES > InstancePtr->bcache_next_offset
            ? (XMMULT_MIXED_BCACHE_CAPACITY_BYTES - InstancePtr->bcache_next_offset)
            : 0));
    d["max_slots"] = XMMULT_MIXED_BCACHE_MAX_SLOTS;
    return d;
}

py::dict xmmult_mixed_profile_stats(XMmult_mixed *InstancePtr) {
    if (InstancePtr == nullptr) {
        throw std::runtime_error("InstancePtr is null");
    }

    const auto &s = InstancePtr->profile_stats;
    constexpr double ns_to_ms = 1.0 / 1000000.0;

    py::dict d;
    d["exec_count"] = py::int_(static_cast<unsigned long long>(s.exec_count));
    d["exec_bslot_count"] = py::int_(static_cast<unsigned long long>(s.exec_bslot_count));
    d["bcache_load_count"] = py::int_(static_cast<unsigned long long>(s.bcache_load_count));

    d["total_ms"] = py::float_(static_cast<double>(s.total_ns) * ns_to_ms);
    d["copy_a_ms"] = py::float_(static_cast<double>(s.copy_a_ns) * ns_to_ms);
    d["copy_b_ms"] = py::float_(static_cast<double>(s.copy_b_ns) * ns_to_ms);
    d["wait_idle_ms"] = py::float_(static_cast<double>(s.wait_idle_ns) * ns_to_ms);
    d["program_regs_ms"] = py::float_(static_cast<double>(s.program_regs_ns) * ns_to_ms);
    d["kernel_wait_ms"] = py::float_(static_cast<double>(s.kernel_wait_ns) * ns_to_ms);
    d["copy_c_ms"] = py::float_(static_cast<double>(s.copy_c_ns) * ns_to_ms);

    d["last_total_ms"] = py::float_(static_cast<double>(s.last_total_ns) * ns_to_ms);
    d["last_copy_a_ms"] = py::float_(static_cast<double>(s.last_copy_a_ns) * ns_to_ms);
    d["last_copy_b_ms"] = py::float_(static_cast<double>(s.last_copy_b_ns) * ns_to_ms);
    d["last_wait_idle_ms"] = py::float_(static_cast<double>(s.last_wait_idle_ns) * ns_to_ms);
    d["last_program_regs_ms"] = py::float_(static_cast<double>(s.last_program_regs_ns) * ns_to_ms);
    d["last_kernel_wait_ms"] = py::float_(static_cast<double>(s.last_kernel_wait_ns) * ns_to_ms);
    d["last_copy_c_ms"] = py::float_(static_cast<double>(s.last_copy_c_ns) * ns_to_ms);

    d["last_a_size_bytes"] = py::int_(static_cast<unsigned long long>(s.last_a_size));
    d["last_b_size_bytes"] = py::int_(static_cast<unsigned long long>(s.last_b_size));
    d["last_c_size_bytes"] = py::int_(static_cast<unsigned long long>(s.last_c_size));
    d["last_m"] = py::int_(s.last_m);
    d["last_n"] = py::int_(s.last_n);
    d["last_k"] = py::int_(s.last_k);
    d["last_mode"] = py::int_(s.last_mode);
    d["last_used_bslot"] = py::bool_(s.last_used_bslot != 0);
    return d;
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
    m.def(
        "xmmult_mixed_execute",
        &xmmult_mixed_execute,
        py::call_guard<py::gil_scoped_release>(),
        "Execute XMmult_mixed operation"
    );
    m.def("xmmult_mixed_bcache_reset", &xmmult_mixed_bcache_reset, "Reset device-side B slot cache");
    m.def("xmmult_mixed_bcache_alloc_slot", &xmmult_mixed_bcache_alloc_slot, py::arg("instance"), py::arg("b_size"), py::arg("align") = 64,
          "Allocate a device-side B slot, returns slot_id or -1");
    m.def("xmmult_mixed_bcache_load_slot", &xmmult_mixed_bcache_load_slot, "Load packed B into a device-side slot");
    m.def(
        "xmmult_mixed_execute_bslot",
        &xmmult_mixed_execute_bslot,
        py::call_guard<py::gil_scoped_release>(),
        "Execute XMmult_mixed using cached B slot"
    );
    m.def("xmmult_mixed_bcache_stats", &xmmult_mixed_bcache_stats, "Get device-side B slot cache stats");
    m.def("xmmult_mixed_profile_reset", &xmmult_mixed_profile_reset, "Reset execute-stage profile stats");
    m.def("xmmult_mixed_profile_stats", &xmmult_mixed_profile_stats, "Get execute-stage profile stats");
    m.def("pack_int8_a", &pack_int8_a, "Pack INT8 matrix A(m, k) to uint32 words");
    m.def("pack_int8_bt", &pack_int8_bt, "Pack INT8 matrix B(k, n) in BT layout to uint32 words");
    m.def("pack_int4_a", &pack_int4_a, "Pack INT4 matrix A(m, k) to uint32 words");
    m.def("pack_int4_bt", &pack_int4_bt, "Pack INT4 matrix B(k, n) in BT layout to uint32 words");
    m.def("pack_fp16_a", &pack_fp16_a, "Pack FP16 matrix A(m, k) to uint32 words");
    m.def("pack_fp16_bt", &pack_fp16_bt, "Pack FP16 matrix B(k, n) in BT layout to uint32 words");
    m.def("quantize_pack_a", &quantize_pack_a, "Quantize+pack A(m, k) for mode 0/1/2, returns (packed, scale)");
    m.def("quantize_pack_bt", &quantize_pack_bt, "Quantize+pack B(k, n) in BT layout for mode 0/1/2, returns (packed, scale)");
    m.def("quantize_pack_a_from_ptr", &quantize_pack_a_from_ptr, "Quantize+pack A from float32 CPU pointer, returns (packed, scale)");
    m.def("quantize_pack_bt_from_ptr", &quantize_pack_bt_from_ptr, "Quantize+pack B(k, n) BT from float32 CPU pointer, returns (packed, scale)");
    m.def("quantize_pack_a_rowwise", &quantize_pack_a_rowwise, "Quantize+pack A(m, k) with per-row scale, returns (packed, scale_row)");
    m.def("quantize_pack_bt_colwise", &quantize_pack_bt_colwise, "Quantize+pack B(k, n) BT with per-column scale, returns (packed, scale_col)");
    m.def("quantize_pack_a_rowwise_from_ptr", &quantize_pack_a_rowwise_from_ptr, "Quantize+pack A from float32 CPU pointer with per-row scale, returns (packed, scale_row)");
    m.def("quantize_pack_bt_colwise_from_ptr", &quantize_pack_bt_colwise_from_ptr, "Quantize+pack B(k, n) BT from float32 CPU pointer with per-column scale, returns (packed, scale_col)");
}
