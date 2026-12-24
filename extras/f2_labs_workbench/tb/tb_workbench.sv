// Self-checking AXI4-Lite testbench for labs_workbench_axil (Labs 0, 1, 2, and 4).
module tb;
    logic        clk = 0;
    always #2 clk = ~clk;  // 250 MHz

    logic        rst;
    logic [31:0] s_axil_awaddr, s_axil_wdata, s_axil_araddr, s_axil_rdata;
    logic [3:0]  s_axil_wstrb;
    logic        s_axil_awvalid, s_axil_awready, s_axil_wvalid, s_axil_wready;
    logic [1:0]  s_axil_bresp, s_axil_rresp;
    logic        s_axil_bvalid, s_axil_bready;
    logic        s_axil_arvalid, s_axil_arready, s_axil_rvalid, s_axil_rready;

    labs_workbench_axil #(.ROM_FILE("build/vectors/silu_rom.hex")) dut (.*);

    logic [15:0] silu_exp [256];
    int errors = 0;

    task automatic axil_write(input logic [31:0] addr, input logic [31:0] data);
        logic aw_done;
        logic w_done;
        aw_done = 1'b0;
        w_done  = 1'b0;
        @(posedge clk);
        s_axil_awaddr  <= addr;
        s_axil_awvalid <= 1'b1;
        s_axil_wdata   <= data;
        s_axil_wstrb   <= 4'hF;
        s_axil_wvalid  <= 1'b1;
        s_axil_bready  <= 1'b1;
        while (!(aw_done && w_done)) begin
            @(posedge clk);
            if (s_axil_awvalid && s_axil_awready) begin
                s_axil_awvalid <= 1'b0;
                aw_done = 1'b1;
            end
            if (s_axil_wvalid && s_axil_wready) begin
                s_axil_wvalid <= 1'b0;
                w_done = 1'b1;
            end
        end
        while (!s_axil_bvalid) @(posedge clk);
        @(posedge clk);
        s_axil_bready <= 1'b0;
    endtask

    task automatic axil_read(input logic [31:0] addr, output logic [31:0] data);
        @(posedge clk);
        s_axil_araddr  <= addr;
        s_axil_arvalid <= 1'b1;
        s_axil_rready  <= 1'b1;
        @(posedge clk);
        while (!s_axil_arready) @(posedge clk);
        s_axil_arvalid <= 1'b0;
        while (!s_axil_rvalid) @(posedge clk);
        data = s_axil_rdata;
        @(posedge clk);
        s_axil_rready <= 1'b0;
    endtask

    task automatic check_eq(input logic [31:0] got, input logic [31:0] want, input string msg);
        if (got !== want) begin
            $display("FAIL: %s got=0x%08h want=0x%08h", msg, got, want);
            errors++;
        end
    endtask

    initial begin
        logic [31:0] v;
        logic [31:0] w;
        logic [127:0] x_bus;
        int i, k, base, lane, idx;
        logic signed [15:0] got16, exp16;

        $readmemh("build/vectors/silu_expected.hex", silu_exp);

        s_axil_awvalid = 1'b0;
        s_axil_wvalid  = 1'b0;
        s_axil_bready  = 1'b0;
        s_axil_arvalid = 1'b0;
        s_axil_rready  = 1'b0;
        s_axil_awaddr  = 32'd0;
        s_axil_wdata   = 32'd0;
        s_axil_wstrb   = 4'hF;
        s_axil_araddr  = 32'd0;

        rst = 1'b1;
        repeat (5) @(posedge clk);
        rst = 1'b0;
        repeat (2) @(posedge clk);

        // ---------------------------------------------------------------- ID / CAPS / SCRATCH
        axil_read(32'h000, v); check_eq(v, 32'h4C41_4253, "ID");
        axil_read(32'h004, v); check_eq(v, 32'h0010_0820, "CAPS");
        axil_write(32'h008, 32'hCAFE_BABE);
        axil_read(32'h008, v); check_eq(v, 32'hCAFE_BABE, "SCRATCH");

        // ---------------------------------------------------------------- Lab 0: counter
        axil_write(32'h100, 32'h4); // clear
        axil_read(32'h104, v); check_eq(v, 32'd0, "LAB0 clear count32");
        axil_read(32'h108, v); check_eq(v, 32'd0, "LAB0 clear count8");
        for (i = 0; i < 5; i++) axil_write(32'h100, 32'h2); // step
        axil_read(32'h104, v); check_eq(v, 32'd5, "LAB0 step count32");
        axil_read(32'h108, v); check_eq(v, 32'd5, "LAB0 step count8");

        // free-run long enough to wrap 8-bit counter at least once
        axil_write(32'h100, 32'h1); // en=1
        repeat (300) @(posedge clk);
        axil_write(32'h100, 32'h0); // en=0
        axil_read(32'h104, v);
        if (v < 32'd260) begin
            $display("FAIL: LAB0 free-run count32=%0d < 260", v);
            errors++;
        end
        axil_read(32'h108, w);
        check_eq(w[7:0], v[7:0], "LAB0 count8 mirrors count32[7:0]");
        check_eq({31'b0, w[8]}, 32'd1, "LAB0 wrap8_sticky");
        axil_read(32'h10C, w);
        check_eq(w, v >> 8, "LAB0 wrap8_cnt");

        // ---------------------------------------------------------------- Lab 1: mac_int8
        axil_write(32'h208, 32'h1); // reset
        axil_read(32'h204, v); check_eq(v, 32'd0, "LAB1 reset acc");
        // clear=1, a=-7 (0xF9), b=13 (0x0D) -> -91
        axil_write(32'h200, (32'h1 << 16) | (32'h0D << 8) | 32'hF9);
        axil_read(32'h204, v); check_eq(v, -32'sd91, "LAB1 -7*13");
        // clear=0, a=5, b=-3 (0xFD) -> -91 + (-15) = -106
        axil_write(32'h200, (32'h0 << 16) | (32'hFD << 8) | 32'h05);
        axil_read(32'h204, v); check_eq(v, -32'sd106, "LAB1 acc -106");
        // clear=1, a=-128 (0x80), b=-128 (0x80) -> +16384
        axil_write(32'h200, (32'h1 << 16) | (32'h80 << 8) | 32'h80);
        axil_read(32'h204, v); check_eq(v, 32'd16384, "LAB1 -128*-128");

        // ---------------------------------------------------------------- Lab 2: dot_stream
        axil_write(32'h310, 32'h2); // reset
        // beat 0 (not last): a = {1,2,3,4,5,6,7,8}, b = {1,1,1,1,1,1,1,1} -> sum = 36
        axil_write(32'h300, 32'h0403_0201);
        axil_write(32'h304, 32'h0807_0605);
        axil_write(32'h308, 32'h0101_0101);
        axil_write(32'h30C, 32'h0101_0101);
        axil_write(32'h310, 32'h0);
        // beat 1 (last): a = {-1,-1,-1,-1,2,2,2,2}, b = {10,10,10,10,5,5,5,5} -> -40 + 40 = 0
        axil_write(32'h300, 32'hFFFF_FFFF);
        axil_write(32'h304, 32'h0202_0202);
        axil_write(32'h308, 32'h0A0A_0A0A);
        axil_write(32'h30C, 32'h0505_0505);
        axil_write(32'h310, 32'h1);
        axil_read(32'h314, v);
        // Backpressure check: unread result holds out_valid=1 and drops in_ready=0
        check_eq(v, 32'h2, "LAB2 backpressure status (out_valid=1, in_ready=0)");

        // Push a second 1-beat vector while stalled (all a=3, b=-2 -> 8*-6 = -48); it waits in pending
        axil_write(32'h300, 32'h0303_0303);
        axil_write(32'h304, 32'h0303_0303);
        axil_write(32'h308, 32'hFEFE_FEFE);
        axil_write(32'h30C, 32'hFEFE_FEFE);
        axil_write(32'h310, 32'h1);
        // Still stalled on vec1 until popped
        axil_read(32'h314, v);
        check_eq(v, 32'h2, "LAB2 still stalled before pop");
        // Pop vec1
        axil_read(32'h318, v);
        check_eq(v, 32'd36, "LAB2 vec1 result");
        // Now vec2 flows through pipeline automatically
        do axil_read(32'h314, v); while (!v[1]);
        axil_read(32'h318, v);
        check_eq(v, -32'sd48, "LAB2 vec2 result after backpressure");
        axil_read(32'h314, v);
        check_eq(v, 32'h1, "LAB2 idle status (out_valid=0, in_ready=1)");

        // ---------------------------------------------------------------- Lab 4: silu_lut (all 256)
        for (i = 0; i < 256; i++) begin
            axil_write(32'h400, i[31:0]);
            do axil_read(32'h408, v); while (!v[0]);
            axil_read(32'h404, v);
            exp16 = $signed(silu_exp[i]);
            got16 = $signed(v[15:0]);
            if (got16 !== exp16 || v !== {{16{exp16[15]}}, exp16}) begin
                $display("FAIL: LAB4 single x=%0d got=0x%08h want=0x%08h", i, v, {{16{exp16[15]}}, exp16});
                errors++;
            end
        end

        // ---------------------------------------------------------------- Lab 4: silu_bank (all 256 in 16 batches)
        for (base = 0; base < 256; base = base + 16) begin
            x_bus = '0;
            for (lane = 0; lane < 16; lane++) begin
                idx = base + lane;
                x_bus[8*lane +: 8] = idx[7:0];
            end
            axil_write(32'h410, x_bus[31:0]);
            axil_write(32'h414, x_bus[63:32]);
            axil_write(32'h418, x_bus[95:64]);
            axil_write(32'h41C, x_bus[127:96]);
            do axil_read(32'h408, v); while (!v[1]);
            for (k = 0; k < 8; k++) begin
                axil_read(32'h420 + 4 * k, v);
                check_eq(v[15:0],  {16'b0, silu_exp[base + 2*k]},     "LAB4 bank even lane");
                check_eq(v[31:16], {16'b0, silu_exp[base + 2*k + 1]}, "LAB4 bank odd lane");
            end
        end

        if (errors == 0) begin
            $display("TEST PASSED");
            $finish;
        end else begin
            $fatal(1, "TEST FAILED with %0d errors", errors);
        end
    end
endmodule
