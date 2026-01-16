//
// mmult_accel.hpp
//
// Header file defining constants, includes, and function prototypes
// for the 16x16 INT8 systolic array accelerator.
//
#ifndef MMULT_ACCEL_HPP
#define MMULT_ACCEL_HPP

#include <ap_int.h>
#include <hls_stream.h>
#include <stdint.h>

// Define the systolic array tile size (16x16)
// static const int TILE_SIZE = 16;
typedef ap_uint<128> MEM_TYPE;

// Top-level function prototype for matrix multiplication accelerator.
// This matches the function we defined in mmult_accel.cpp
extern "C"
{
    void mmult_mixed(const MEM_TYPE *A_mem, const MEM_TYPE *B_mem, MEM_TYPE *C_mem,
        int N, int K, int M, int mode, int update_A);
}

#endif // MMULT_ACCEL_HPP
