#!/usr/bin/env python3
"""Small testbench from BlackParrot's own one: bp_tb.py <black-parrot tree> <out.sv>
Keeps the wrapper, configuration loader, DRAM model and host. Clock and reset become ports; tracers, co-simulation,
watchdog and checkers are left out. Adds exit_o ({code, done}) and, with +trace, one line per retired instruction."""
import re, sys
s = open(sys.argv[1] + "/bp_top/test/tb/bp_tethered/testbench.sv").read()
def cut(a, b):
    global s; i = s.index(a); j = s.index(b, i); s = s[:i] + s[j:]
cut("  bsg_nonsynth_clock_gen", "  logic loader_done_lo;")
cut("  wire perf_en_li", "\nendmodule")
k = s.index("   );", s.index("max_cycle_p")); s = s[:k] + "   )\n  (input clk_i, input reset_i, output logic [8:0] exit_o);\n" + s[k + 5:]
s = re.sub(r"  bit dut_clk, dut_reset;\n  bit tb_clk, tb_reset;", "  wire dut_clk = clk_i, dut_reset = reset_i;", s)
s = s.replace("\nendmodule", '''
  always_ff @(posedge clk_i) exit_o <= reset_i ? '0 : host.finish_w_v_li ? {host.data_lo[0+:8], 1'b1} : exit_o;
  int unsigned cyc; always_ff @(posedge clk_i) cyc <= reset_i ? 0 : cyc + 1;
  bind bp_be_top bp_retire_trace #(.bp_params_p(bp_params_p)) rtrace (.clk_i(clk_i), .reset_i(reset_i), .cyc_i(testbench.cyc));
endmodule

module bp_retire_trace import bp_common_pkg::*; import bp_be_pkg::*;
 #(parameter bp_params_e bp_params_p = e_bp_default_cfg `declare_bp_proc_params(bp_params_p))
  (input clk_i, input reset_i, input int unsigned cyc_i);
  `declare_bp_be_if(vaddr_width_p, paddr_width_p, asid_width_p, branch_metadata_fwd_width_p, fetch_ptr_p, issue_ptr_p);
  wire bp_be_commit_pkt_s c = calculator.commit_pkt_o;
  bit on; initial on = $test$plusargs("trace");
  always_ff @(posedge clk_i) if (on & ~reset_i)
    if (c.instret) $fwrite(32'h80000002, "%0d %h %h h%0d 0\\n", cyc_i, 64'(c.pc), 32'(c.instr), calculator.pipe_sys.csr.mhartid_lo);
    else if (c.exception | c._interrupt) $fwrite(32'h80000002, "%0d trap %h h%0d 0\\n", cyc_i, 64'(c.npc), calculator.pipe_sys.csr.mhartid_lo);
endmodule''', 1)
open(sys.argv[2], "w").write(s)
