#!/usr/bin/env python3
"""Derive a small testbench from CVA6's own ariane_testharness.sv: same core, bus, memory,
CLINT and peripherals; the instruction-trace encoder, SimDTM, SimJTAG and text tracer are
left out (they need Spike's front-end server). cva6_tb.py <cva6 tree> <out.sv>"""
import re, sys
root, out = sys.argv[1:3]
s = open(root + "/corev_apu/tb/ariane_testharness.sv").read()
s = s.replace('`include "custom_uvm_macros.svh"', '').replace('parameter bit          InclSimDTM        = 1\'b1', 'parameter bit          InclSimDTM        = 1\'b0')
s = re.sub(r"  // SiFive's SimJTAG Module.*?\n  \);\n", "  assign {jtag_TCK, jtag_TMS, jtag_TDI, jtag_exit} = '0; assign jtag_TRSTn = 1'b1;\n", s, count=1, flags=re.S)
s = re.sub(r"  if \(InclSimDTM\) begin.*?end else begin(.*?)\n  end\n", r"\1\n  assign dmi_req.addr = '0; assign dmi_req.data = '0; assign dmi_resp_ready = 1'b1;\n", s, count=1, flags=re.S)
a = s.index("    cva6_iti #("); b = s.index("  cva6_rvfi #(", a); s = s[:a] + s[b:]
a = s.index("  rvfi_tracer  #("); b = s.index("`ifdef AXI_SVA", a)
s = s[:a] + """  // End of test: the program writes an odd value to tohost, or the run times out (C++ side).
  longint unsigned tohost; initial if (!$value$plusargs("tohost=%h", tohost)) tohost = 0;
  logic [31:0] exit_q; assign rvfi_exit = exit_q; assign tracer_exit = exit_q;
  always_ff @(posedge clk_i) begin
    if (!rst_ni) exit_q <= '0;
    else for (int i = 0; i < CVA6Cfg.NrCommitPorts; i++)
      if (rvfi_instr[i].valid && rvfi_instr[i].mem_wmask != 0 && tohost != 0 && rvfi_instr[i].mem_paddr == tohost && rvfi_instr[i].mem_wdata[0])
        exit_q <= rvfi_instr[i].mem_wdata[31:0];
  end
  // Retired instructions, for the commit count and an architectural trace on request.
  int unsigned cyc; always_ff @(posedge clk_i) cyc <= rst_ni ? cyc + 1 : 0;
  bit tron; int tf; initial begin tron = $test$plusargs("trace"); if (tron) tf = $fopen("/dev/stderr", "w"); end
  always_ff @(posedge clk_i) if (tron && rst_ni) for (int i = 0; i < CVA6Cfg.NrCommitPorts; i++) begin
    if (rvfi_instr[i].valid) $fwrite(tf, "%0d %h %h x%0d %h\\n", cyc, rvfi_instr[i].pc_rdata, rvfi_instr[i].insn, rvfi_instr[i].rd_addr, rvfi_instr[i].rd_wdata);
    else if (rvfi_instr[i].trap) $fwrite(tf, "%0d trap %h cause %h\\n", cyc, rvfi_instr[i].pc_rdata, rvfi_instr[i].cause);
  end

""" + s[b:]
open(out, "w").write(s)
