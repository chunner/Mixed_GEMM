#include "../common/common_types.h"

void mult_int(axis_stream& in_stream, axis_stream& out_stream) {
#pragma HLS INTERFACE axis port=in_stream
#pragma HLS INTERFACE axis port=out_stream
#pragma HLS INTERFACE ap_ctrl_none port=return

    // 读取数据
    axis_t temp_in = in_stream.read();
    
    // 提取操作数 (假设低32位是OpA, 次32位是OpB)
    int opA = temp_in.data.range(31, 0).to_int();
    int opB = temp_in.data.range(63, 32).to_int();
    
    // 计算
    int res = opA * opB;

    // 写入结果
    axis_t temp_out = temp_in; // 保持 keep, last 等信号
    temp_out.data = 0;         // 清空
    temp_out.data.range(31, 0) = res; // 写入结果
    
    out_stream.write(temp_out);
}