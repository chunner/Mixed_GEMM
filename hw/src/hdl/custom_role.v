// axis_multiplier.v
module axis_multiplier #(
    parameter integer DATA_WIDTH = 8,
    parameter integer CONSTANT_VALUE = 3 
) (
    // Clock and Reset
    input wire aclk,
    input wire aresetn,

    // AXI-Stream Slave Interface (Input)
    input  wire [DATA_WIDTH-1:0] s_axis_tdata,
    input  wire                    s_axis_tvalid,
    output wire                    s_axis_tready,
    input  wire                    s_axis_tlast,
    input  wire [(DATA_WIDTH/8)-1:0] s_axis_tkeep,
    input  wire [2:0]               s_axis_tid,


    // AXI-Stream Master Interface (Output)
    output wire  [DATA_WIDTH-1:0] m_axis_tdata,
    output wire                     m_axis_tvalid,
    input  wire                    m_axis_tready,
    output wire                     m_axis_tlast,
    output wire [(DATA_WIDTH/8)-1:0] m_axis_tkeep,
    output wire [2:0]               m_axis_tid
);

    // Internal register for pipelining
    reg [DATA_WIDTH-1:0] multiplied_data_reg;
    reg                    tvalid_reg;
    reg                    tlast_reg;
    reg [(DATA_WIDTH/8)-1:0] tkeep_reg;
    reg [2:0]               tid_reg;
    
    // The multiplication logic
    // We multiply the input data by the constant
    wire [DATA_WIDTH-1:0] multiplied_result;
    assign multiplied_result = s_axis_tdata * CONSTANT_VALUE;

    // Logic to handle data transfer and handshaking
    // We are ready to accept new data if the downstream is ready OR 
    // if the current pipeline stage is empty (tvalid_reg is low)
    assign s_axis_tready = m_axis_tready || !tvalid_reg;

    always @(posedge aclk) begin
        if (!aresetn) begin
            // Reset condition
            multiplied_data_reg <= 0;
            tvalid_reg          <= 1'b0;
            tlast_reg           <= 1'b0;
            tkeep_reg           <= 0;
            tid_reg             <= 0;
        end else begin
            // If the handshake is happening (data is being transferred)
            if (s_axis_tready && s_axis_tvalid) begin
                multiplied_data_reg <= multiplied_result;
                tvalid_reg          <= 1'b1; // Data in the pipeline is now valid
                tlast_reg           <= s_axis_tlast;
                tkeep_reg           <= s_axis_tkeep;
                tid_reg             <= s_axis_tid;
            end 
            // If the downstream consumer is not ready, we hold the data
            else if (!m_axis_tready) begin
                // Hold the current value, do nothing
            end 
            // If downstream is ready and we have valid data, clear the pipeline stage
            else begin
                tvalid_reg <= 1'b0;
            end
        end
    end

    // Assign registered values to the output
    assign m_axis_tdata  = multiplied_data_reg;
    assign m_axis_tvalid = tvalid_reg;
    assign m_axis_tlast  = tlast_reg;
    assign m_axis_tkeep  = tkeep_reg;
    assign m_axis_tid    = tid_reg;

endmodule