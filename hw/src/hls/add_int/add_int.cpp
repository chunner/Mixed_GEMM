#include "../common/common_types.h"

void add_int(axis_stream& in_mult_stream, axis_stream& out_stream) {
#pragma HLS INTERFACE axis port=in_mult_stream
#pragma HLS INTERFACE axis port=out_stream
#pragma HLS INTERFACE ap_ctrl_none port=return

    axis_t temp_in = in_mult_stream.read();
    
    int opA = temp_in.data.range(31, 0).to_int();
    int opB = 100; // 这里的加法逻辑可以是 +100
    
    int res = opA + opB;

    axis_t temp_out = temp_in;
    temp_out.data.range(31, 0) = res;
    
    out_stream.write(temp_out);
}