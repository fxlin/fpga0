// Self-checking testbench for Lab 8's bridgeless 512-bit F2 wrapper (llm_f2_512_wrapper):
// replays all 603 tiny-LLM GEMV calls through 4x Lab 3 gemv_w4a8 directly into a 512-bit AXI4
// HBM2 slave model at 0x10_0000_0000, asserting strict 64B full-width alignment (AxSIZE==6).
module tb;
    `include "params.svh"
    parameter int N_RUN = 603;

    localparam int N_ENG          = 4;
    localparam int BEAT_W         = 16 + 4 * VEC_P;
    localparam logic [63:0] HBM_WMEM = 64'h0000_0010_0000_0000;
    localparam logic [63:0] HBM_ACT  = 64'h0000_0010_0010_0000;
    localparam logic [63:0] HBM_Y    = 64'h0000_0010_0020_0000;
    localparam int MEM_BYTES = 256 * 1024;
    localparam int WMEM_OFF  = 0;
    localparam int ACT_OFF   = 128 * 1024;
    localparam int Y_OFF     = 192 * 1024;

    logic clk = 0;
    always #2 clk = ~clk; // 250 MHz
    logic rst_n;

    logic [11:0]  s_axil_awaddr, s_axil_araddr;
    logic         s_axil_awvalid, s_axil_awready, s_axil_wvalid, s_axil_wready;
    logic [31:0]  s_axil_wdata, s_axil_rdata;
    logic [3:0]   s_axil_wstrb;
    logic [1:0]   s_axil_bresp, s_axil_rresp;
    logic         s_axil_bvalid, s_axil_bready, s_axil_arvalid, s_axil_arready;
    logic         s_axil_rvalid, s_axil_rready;

    logic [15:0]  m_axi_awid, m_axi_bid, m_axi_arid, m_axi_rid;
    logic [63:0]  m_axi_awaddr, m_axi_araddr, m_axi_wstrb;
    logic [7:0]   m_axi_awlen, m_axi_arlen;
    logic [2:0]   m_axi_awsize, m_axi_arsize;
    logic [1:0]   m_axi_awburst, m_axi_arburst, m_axi_bresp, m_axi_rresp;
    logic         m_axi_awvalid, m_axi_awready, m_axi_wlast, m_axi_wvalid, m_axi_wready;
    logic         m_axi_bvalid, m_axi_bready, m_axi_arvalid, m_axi_arready;
    logic         m_axi_rlast, m_axi_rvalid, m_axi_rready;
    logic [511:0] m_axi_wdata, m_axi_rdata;

    llm_f2_512_wrapper dut (.*);

    // Byte-addressable 512-bit AXI4 HBM2 slave model (SUPPORTS_NARROW_BURST=0 enforced)
    byte mem [MEM_BYTES];
    function automatic int hbm_to_off(input logic [63:0] addr);
        if (addr >= HBM_Y && addr < HBM_Y + 64'd65536)          return Y_OFF + int'(addr - HBM_Y);
        else if (addr >= HBM_ACT && addr < HBM_ACT + 64'd65536) return ACT_OFF + int'(addr - HBM_ACT);
        else if (addr >= HBM_WMEM && addr < HBM_WMEM + 64'd131072) return WMEM_OFF + int'(addr - HBM_WMEM);
        else return -1;
    endfunction

    // Write channel slave
    logic        wr_busy;
    logic [63:0] wr_addr;
    logic [2:0]  wr_size;
    logic [15:0] wr_id;
    assign m_axi_awready = !wr_busy && !m_axi_bvalid;
    assign m_axi_wready  = wr_busy;
    assign m_axi_bresp   = 2'b00;
    assign m_axi_bid     = wr_id;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            wr_busy      <= 1'b0;
            m_axi_bvalid <= 1'b0;
        end else begin
            if (m_axi_awvalid && m_axi_awready) begin
                logic [63:0] end_w;
                end_w = m_axi_awaddr + ({56'd0, m_axi_awlen} << 6);
                if (m_axi_awsize !== 3'd6 || m_axi_awaddr[5:0] !== 6'd0 || m_axi_awaddr[63:12] !== end_w[63:12])
                    $fatal(1, "bad AW: addr=0x%h len=%0d size=%0d", m_axi_awaddr, m_axi_awlen, m_axi_awsize);
                wr_busy <= 1'b1;
                wr_addr <= m_axi_awaddr;
                wr_size <= m_axi_awsize;
                wr_id   <= m_axi_awid;
            end
            if (m_axi_wvalid && m_axi_wready) begin
                automatic int base_off = hbm_to_off({wr_addr[63:6], 6'b0});
                if (base_off < 0) $fatal(1, "AXI write OOB addr=0x%h", wr_addr);
                for (int b = 0; b < 64; b++) begin
                    if (m_axi_wstrb[b]) mem[base_off + b] <= m_axi_wdata[8*b +: 8];
                end
                wr_addr <= wr_addr + (64'd1 << wr_size);
                if (m_axi_wlast) begin
                    wr_busy      <= 1'b0;
                    m_axi_bvalid <= 1'b1;
                end
            end
            if (m_axi_bvalid && m_axi_bready) m_axi_bvalid <= 1'b0;
        end
    end

    // Read channel slave (32 outstanding bursts across ARID=0 and ARID=1)
    localparam int RQ_DEPTH = 32;
    logic [63:0] rq_addr [RQ_DEPTH];
    logic [7:0]  rq_left [RQ_DEPTH];
    logic [2:0]  rq_size [RQ_DEPTH];
    logic [15:0] rq_id   [RQ_DEPTH];
    logic [4:0]  rq_wr, rq_rd;
    logic [5:0]  rq_cnt;
    assign m_axi_arready = (rq_cnt < 6'(RQ_DEPTH));
    assign m_axi_rresp   = 2'b00;

    wire rq_push = m_axi_arvalid && m_axi_arready;
    wire rq_has  = (rq_cnt != 6'd0);
    assign m_axi_rvalid = rq_has;
    assign m_axi_rid    = rq_id[rq_rd];
    assign m_axi_rlast  = (rq_left[rq_rd] == 8'd0);

    always_comb begin
        automatic int off = hbm_to_off({rq_addr[rq_rd][63:6], 6'b0});
        m_axi_rdata = 512'd0;
        if (rq_has && off >= 0) begin
            for (int b = 0; b < 64; b++) m_axi_rdata[8*b +: 8] = mem[off + b];
        end
    end

    wire r_hs   = m_axi_rvalid && m_axi_rready;
    wire rq_pop = r_hs && m_axi_rlast;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            rq_wr <= 5'd0; rq_rd <= 5'd0; rq_cnt <= 6'd0;
        end else begin
            if (rq_push) begin
                logic [63:0] end_r;
                end_r = m_axi_araddr + ({56'd0, m_axi_arlen} << 6);
                if (m_axi_arsize !== 3'd6 || m_axi_araddr[5:0] !== 6'd0 || m_axi_araddr[63:12] !== end_r[63:12])
                    $fatal(1, "bad AR: addr=0x%h len=%0d size=%0d", m_axi_araddr, m_axi_arlen, m_axi_arsize);
                rq_addr[rq_wr] <= m_axi_araddr;
                rq_left[rq_wr] <= m_axi_arlen;
                rq_size[rq_wr] <= m_axi_arsize;
                rq_id[rq_wr]   <= m_axi_arid;
                rq_wr          <= rq_wr + 5'd1;
            end
            if (r_hs) begin
                if (rq_left[rq_rd] == 8'd0) rq_rd <= rq_rd + 5'd1;
                else begin
                    rq_addr[rq_rd] <= rq_addr[rq_rd] + (64'd1 << rq_size[rq_rd]);
                    rq_left[rq_rd] <= rq_left[rq_rd] - 8'd1;
                end
            end
            case ({rq_push, rq_pop})
                2'b10: rq_cnt <= rq_cnt + 6'd1;
                2'b01: rq_cnt <= rq_cnt - 6'd1;
                default: ;
            endcase
        end
    end

    // AXI-Lite helper tasks
    task automatic axil_write(input logic [11:0] addr, input logic [31:0] data);
        logic aw_done, w_done;
        aw_done = 1'b0; w_done = 1'b0;
        @(posedge clk);
        s_axil_awaddr  <= addr; s_axil_awvalid <= 1'b1;
        s_axil_wdata   <= data; s_axil_wstrb   <= 4'hF; s_axil_wvalid <= 1'b1;
        s_axil_bready  <= 1'b1;
        while (!(aw_done && w_done)) begin
            @(posedge clk);
            if (s_axil_awvalid && s_axil_awready) begin s_axil_awvalid <= 1'b0; aw_done = 1'b1; end
            if (s_axil_wvalid  && s_axil_wready)  begin s_axil_wvalid  <= 1'b0; w_done  = 1'b1; end
        end
        while (!s_axil_bvalid) @(posedge clk);
        @(posedge clk);
        s_axil_bready <= 1'b0;
    endtask

    task automatic axil_read(input logic [11:0] addr, output logic [31:0] data);
        @(posedge clk);
        s_axil_araddr <= addr; s_axil_arvalid <= 1'b1; s_axil_rready <= 1'b1;
        @(posedge clk);
        while (!s_axil_arready) @(posedge clk);
        s_axil_arvalid <= 1'b0;
        while (!s_axil_rvalid) @(posedge clk);
        data = s_axil_rdata;
        @(posedge clk);
        s_axil_rready <= 1'b0;
    endtask

    logic [BEAT_W-1:0] wbeats [8192];
    logic [127:0]      acts   [VEC_N_ACT];
    logic [47:0]       exps   [VEC_N_Y];
    logic [31:0]       calls  [VEC_N_CALLS * 7];
    int layer_base1x [0:15];
    int layer_base512[0:15];

    initial begin
        int n_run, n_layers, next_b512, found, rg, row_groups, b512, beats512;
        int base1x, rows, kb, gb, act_off, y_off, errors, total_perf, c, k, r, b, e;
        logic [31:0] v;
        logic [63:0] got64, exp64;

        $readmemh("build/vectors/weights.hex",  wbeats);
        $readmemh("build/vectors/act.hex",      acts);
        $readmemh("build/vectors/expected.hex", exps);
        $readmemh("build/vectors/calls.hex",    calls);

        for (k = 0; k < MEM_BYTES; k++) mem[k] = 8'd0;
        n_run     = (N_RUN == 0 || N_RUN > VEC_N_CALLS) ? VEC_N_CALLS : N_RUN;
        n_layers  = 0;
        next_b512 = 0;

        // Pack each unique layer 4-row-interleaved into 512-bit (64 B) HBM2 words
        for (c = 0; c < n_run; c++) begin
            base1x = int'(calls[7*c + 0]);
            rows   = int'(calls[7*c + 2]);
            kb     = int'(calls[7*c + 3]);
            found  = -1;
            for (int l = 0; l < n_layers; l++) if (layer_base1x[l] == base1x) found = l;
            if (found < 0) begin
                layer_base1x[n_layers]  = base1x;
                layer_base512[n_layers] = next_b512;
                n_layers++;
                row_groups = (rows + N_ENG - 1) / N_ENG;
                for (rg = 0; rg < row_groups; rg++) begin
                    for (b = 0; b < kb; b++) begin
                        for (e = 0; e < N_ENG; e++) begin
                            r = rg * N_ENG + e;
                            if (r < rows) begin
                                for (int by = 0; by < 10; by++) begin
                                    mem[WMEM_OFF + 64*(next_b512 + rg*kb + b) + 16*e + by] =
                                        wbeats[base1x + r*kb + b][8*by +: 8];
                                end
                            end
                        end
                    end
                end
                next_b512 += row_groups * kb;
            end
        end

        s_axil_awvalid = 0; s_axil_wvalid = 0; s_axil_bready = 0;
        s_axil_arvalid = 0; s_axil_rready = 0; s_axil_wstrb = 4'hF;
        s_axil_awaddr = 0; s_axil_wdata = 0; s_axil_araddr = 0;
        rst_n = 0;
        repeat (10) @(posedge clk);
        rst_n = 1;
        repeat (5) @(posedge clk);

        axil_read(12'h100, v);
        if (v !== 32'h4C4C_4D34) $fatal(1, "bad ID: 0x%08h", v);

        axil_write(12'h004, 32'd1);
        axil_write(12'h008, 32'd1);
        axil_write(12'h010, HBM_WMEM[31:0]); axil_write(12'h014, HBM_WMEM[63:32]);
        axil_write(12'h01C, HBM_ACT[31:0]);  axil_write(12'h020, HBM_ACT[63:32]);
        axil_write(12'h028, HBM_Y[31:0]);    axil_write(12'h02C, HBM_Y[63:32]);

        errors = 0; total_perf = 0;
        for (c = 0; c < n_run; c++) begin
            base1x  = int'(calls[7*c + 0]);
            rows    = int'(calls[7*c + 2]);
            kb      = int'(calls[7*c + 3]);
            gb      = int'(calls[7*c + 4]);
            act_off = int'(calls[7*c + 5]);
            y_off   = int'(calls[7*c + 6]);

            b512 = 0;
            for (int l = 0; l < n_layers; l++) if (layer_base1x[l] == base1x) b512 = layer_base512[l];
            beats512 = ((rows + N_ENG - 1) / N_ENG) * kb;

            for (k = 0; k < kb; k++) begin
                for (b = 0; b < 16; b++) mem[ACT_OFF + 16*k + b] = acts[act_off + k][8*b +: 8];
            end

            axil_write(12'h034, 32'(b512));
            axil_write(12'h03C, 32'(beats512));
            axil_write(12'h044, 32'(rows));
            axil_write(12'h04C, 32'(kb));
            axil_write(12'h054, 32'(gb));
            axil_write(12'h000, 32'h01);

            do axil_read(12'h000, v); while (!v[1]);
            axil_write(12'h000, 32'h10);
            axil_read(12'h00C, v);
            axil_read(12'h104, v);
            total_perf += int'(v);

            for (r = 0; r < rows; r++) begin
                for (b = 0; b < 8; b++) got64[8*b +: 8] = mem[Y_OFF + 8*r + b];
                exp64 = {{16{exps[y_off + r][47]}}, exps[y_off + r]};
                if (got64 !== exp64) begin
                    $display("MISMATCH call %0d row %0d: got=0x%016h exp=0x%016h", c, r, got64, exp64);
                    errors++;
                    if (errors >= 16) $fatal(1, "too many mismatches");
                end
            end
        end

        axil_read(12'h108, v);
        $display("%0d GEMV calls through bridgeless 512b F2 wrapper (4x), %0d mismatches, perf=%.0f cyc/call, dbg=0x%08h",
                 n_run, errors, real'(total_perf) / real'(n_run), v);
        if (errors == 0 && total_perf > 0 && v == 32'd0) begin
            $display("TEST PASSED");
            $finish;
        end else begin
            $fatal(1, "TEST FAILED with %0d errors (dbg=0x%08h)", errors, v);
        end
    end
endmodule
