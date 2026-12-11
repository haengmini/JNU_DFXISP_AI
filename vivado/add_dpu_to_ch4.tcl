# =============================================================================
# add_dpu_to_ch4.tcl -- 2B 완료 프로젝트(dfx_ch2)를 save_project_as로 복사해
#                       DPUCZDX8G(B4096)를 추가하고 validate_bd_design까지 수행
#
# 사용법 (읽기 전용 원본 dfx_ch2는 수정하지 않음):
#   vivado -mode batch -source add_dpu_to_ch4.tcl -tclargs <MODE>
#     MODE = validate | synth | impl | all
# =============================================================================

set mode "validate"
if {[llength $argv] >= 1} {
    set mode [lindex $argv 0]
}
if {$mode ni {validate synth impl bits all}} {
    error "Invalid mode '$mode'. Use: validate | synth | impl | bits | all"
}

# 경로: 이 스크립트는 JNU_DFXISP_AI/vivado/ 안에 있다. 2장 B 저장소와 DPU IP 저장소 위치는 환경 변수로 바꿀 수 있다.
#   DFX_REPO   : JNU_DFXISP_DFX 저장소 (기본: 이 저장소와 같은 폴더의 JNU_DFXISP_DFX)
#   DPU_IP_REPO: DPUCZDX8G_v4_1_0 의 상위 폴더 (기본: JNU_DFXISP_AI/ip_repo)
set here     [file dirname [file normalize [info script]]]
set ai_repo  [file dirname $here]
set dfx_repo [expr {[info exists ::env(DFX_REPO)]    ? $::env(DFX_REPO)    : [file join [file dirname $ai_repo] JNU_DFXISP_DFX]}]
set dpu_repo [expr {[info exists ::env(DPU_IP_REPO)] ? $::env(DPU_IP_REPO) : [file join $ai_repo ip_repo]}]
set src_xpr  "$dfx_repo/vivado_workspace/dfx_ch2/dfx_ch2.xpr"
set dst_dir  "$ai_repo/vivado_workspace/ch4_dpu"
if {![file isdirectory [file join $dpu_repo DPUCZDX8G_v4_1_0]]} {
    error "DPUCZDX8G_v4_1_0 not found under $dpu_repo. Put it there or set DPU_IP_REPO."
}
set reports  "$dst_dir/reports"
set exports  "$dst_dir/exports"

set_param general.maxThreads 4
set t0 [clock seconds]

if {$mode eq "validate" || $mode eq "all"} {
    file delete -force $dst_dir
    file mkdir $dst_dir $reports $exports

    # 1. Open original dfx_ch2 read-only and copy via save_project_as
    open_project -read_only $src_xpr
    save_project_as ch4_dpu $dst_dir -force
    close_project

    open_project "$dst_dir/ch4_dpu.xpr"

    # 2. Append DPUCZDX8G IP repo path
    set cur_repos [get_property IP_REPO_PATHS [current_project]]
    if {[lsearch -exact $cur_repos $dpu_repo] < 0} {
        lappend cur_repos $dpu_repo
        set_property IP_REPO_PATHS $cur_repos [current_project]
    }
    update_ip_catalog -rebuild

    # 3. Open top BD (dfx_ch2.bd inside copied project)
    set top_bd [get_files */dfx_ch2.bd]
    open_bd_design $top_bd

    # 3b. ZCU104 PS 주변장치(UART0/SD1/DDR4 등) 적용 -- 2B BD에는 PS 주변장치가 비어 있다
    source [file join $here zcu104_ps_config.tcl]

    set ps [get_bd_cells zynq_ultra_ps_e_0]

    # 4. Enable PS HPC0 (GP0), HP1 (GP3), HP2 (GP4), and IRQ0
    set_property -dict [list \
        CONFIG.PSU__USE__S_AXI_GP0 {1} \
        CONFIG.PSU__USE__S_AXI_GP3 {1} \
        CONFIG.PSU__USE__S_AXI_GP4 {1} \
        CONFIG.PSU__USE__IRQ0 {1} \
        CONFIG.PSU__SAXIGP0__DATA_WIDTH {128} \
        CONFIG.PSU__SAXIGP3__DATA_WIDTH {128} \
        CONFIG.PSU__SAXIGP4__DATA_WIDTH {128} \
    ] $ps

    # 5. Expand control_smc NUM_MI 5 -> 6 (M05_AXI for DPU S_AXI)
    set_property CONFIG.NUM_MI {6} [get_bd_cells control_smc]

    # 6. Create DPU IP (dpuczdx8g:4.1) with TF parameters
    set dpu [create_bd_cell -type ip -vlnv xilinx.com:ip:dpuczdx8g:4.1 dpuczdx8g_0]
    set_property -dict [list \
        CONFIG.ARCH {4096} \
        CONFIG.VER_DPU_NUM {1} \
        CONFIG.SFM_ENA {0} \
        CONFIG.URAM_N_USER {46} \
        CONFIG.DWCV_ENA {1} \
        CONFIG.POOL_AVERAGE {1} \
        CONFIG.CONV_RELU_ADDON {3} \
        CONFIG.AXI_PROTOCOL {1} \
        CONFIG.HP_DATA_BW {128} \
        CONFIG.S_AXI_CLK_INDEPENDENT {1} \
    ] $dpu

    # 7. Create clk_wiz_0 (100 MHz -> 600 MHz / 300 MHz Matched Routing) & resets
    set clkwiz [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz:6.0 clk_wiz_0]
    set_property -dict [list \
        CONFIG.NUM_OUT_CLKS {2} \
        CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {600.000} \
        CONFIG.CLKOUT1_MATCHED_ROUTING {true} \
        CONFIG.CLKOUT2_USED {true} \
        CONFIG.CLKOUT2_REQUESTED_OUT_FREQ {300.000} \
        CONFIG.CLKOUT2_MATCHED_ROUTING {true} \
        CONFIG.RESET_TYPE {ACTIVE_LOW} \
        CONFIG.RESET_PORT {resetn} \
    ] $clkwiz

    set rst600 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_dpu_600M]
    set rst300 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_dpu_300M]

    # 8. Create 1:1 SmartConnects for DPU INSTR / DATA0 / DATA1
    foreach smc {smc_dpu_instr smc_dpu_data0 smc_dpu_data1} {
        set c [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 $smc]
        set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $c
    }

    # 9. Create xlconcat_0 (2 ports: In0=dpu0_interrupt, In1=reserved_isp_irq_zero)
    set xlc [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat:2.1 xlconcat_0]
    set_property CONFIG.NUM_PORTS {2} $xlc
    set irq_zero [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 reserved_isp_irq_zero]
    set_property -dict [list CONFIG.CONST_WIDTH {1} CONFIG.CONST_VAL {0}] $irq_zero

    # 10. Connect clocks & resets
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] \
        [get_bd_pins clk_wiz_0/clk_in1] \
        [get_bd_pins dpuczdx8g_0/s_axi_aclk]

    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] \
        [get_bd_pins clk_wiz_0/resetn] \
        [get_bd_pins rst_dpu_600M/ext_reset_in] \
        [get_bd_pins rst_dpu_300M/ext_reset_in]

    connect_bd_net [get_bd_pins rst_ps8_0_100M/peripheral_aresetn] \
        [get_bd_pins dpuczdx8g_0/s_axi_aresetn]

    connect_bd_net [get_bd_pins clk_wiz_0/clk_out1] \
        [get_bd_pins dpuczdx8g_0/dpu_2x_clk] \
        [get_bd_pins rst_dpu_600M/slowest_sync_clk]

    connect_bd_net [get_bd_pins clk_wiz_0/clk_out2] \
        [get_bd_pins dpuczdx8g_0/m_axi_dpu_aclk] \
        [get_bd_pins rst_dpu_300M/slowest_sync_clk] \
        [get_bd_pins smc_dpu_instr/aclk] \
        [get_bd_pins smc_dpu_data0/aclk] \
        [get_bd_pins smc_dpu_data1/aclk] \
        [get_bd_pins zynq_ultra_ps_e_0/saxihpc0_fpd_aclk] \
        [get_bd_pins zynq_ultra_ps_e_0/saxihp1_fpd_aclk] \
        [get_bd_pins zynq_ultra_ps_e_0/saxihp2_fpd_aclk]

    connect_bd_net [get_bd_pins clk_wiz_0/locked] \
        [get_bd_pins rst_dpu_600M/dcm_locked] \
        [get_bd_pins rst_dpu_300M/dcm_locked]

    connect_bd_net [get_bd_pins rst_dpu_600M/peripheral_aresetn] \
        [get_bd_pins dpuczdx8g_0/dpu_2x_resetn]

    connect_bd_net [get_bd_pins rst_dpu_300M/peripheral_aresetn] \
        [get_bd_pins dpuczdx8g_0/m_axi_dpu_aresetn] \
        [get_bd_pins smc_dpu_instr/aresetn] \
        [get_bd_pins smc_dpu_data0/aresetn] \
        [get_bd_pins smc_dpu_data1/aresetn]

    # 11. Connect AXI interfaces
    connect_bd_intf_net [get_bd_intf_pins control_smc/M05_AXI] [get_bd_intf_pins dpuczdx8g_0/S_AXI]
    connect_bd_intf_net [get_bd_intf_pins dpuczdx8g_0/DPU0_M_AXI_INSTR] [get_bd_intf_pins smc_dpu_instr/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins smc_dpu_instr/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HPC0_FPD]
    connect_bd_intf_net [get_bd_intf_pins dpuczdx8g_0/DPU0_M_AXI_DATA0] [get_bd_intf_pins smc_dpu_data0/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins smc_dpu_data0/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP1_FPD]
    connect_bd_intf_net [get_bd_intf_pins dpuczdx8g_0/DPU0_M_AXI_DATA1] [get_bd_intf_pins smc_dpu_data1/S00_AXI]
    connect_bd_intf_net [get_bd_intf_pins smc_dpu_data1/M00_AXI] [get_bd_intf_pins zynq_ultra_ps_e_0/S_AXI_HP2_FPD]

    # 12. Connect interrupt
    connect_bd_net [get_bd_pins dpuczdx8g_0/dpu0_interrupt] [get_bd_pins xlconcat_0/In0]
    connect_bd_net [get_bd_pins reserved_isp_irq_zero/dout] [get_bd_pins xlconcat_0/In1]
    connect_bd_net [get_bd_pins xlconcat_0/dout] [get_bd_pins zynq_ultra_ps_e_0/pl_ps_irq0]

    # 13. Assign addresses explicitly (avoid Connection Automation pitfalls)
    assign_bd_address -target_address_space [get_bd_addr_spaces zynq_ultra_ps_e_0/Data] \
        -offset 0xA1000000 -range 16M [get_bd_addr_segs dpuczdx8g_0/S_AXI/reg0]

    assign_bd_address -target_address_space [get_bd_addr_spaces dpuczdx8g_0/DPU0_M_AXI_INSTR] \
        -offset 0x00000000 -range 2G [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP0/HPC0_DDR_LOW]
    assign_bd_address -target_address_space [get_bd_addr_spaces dpuczdx8g_0/DPU0_M_AXI_DATA0] \
        -offset 0x00000000 -range 2G [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP3/HP1_DDR_LOW]
    assign_bd_address -target_address_space [get_bd_addr_spaces dpuczdx8g_0/DPU0_M_AXI_DATA1] \
        -offset 0x00000000 -range 2G [get_bd_addr_segs zynq_ultra_ps_e_0/SAXIGP4/HP2_DDR_LOW]

    # 14. Validate & save BD, print key checks
    validate_bd_design -force
    save_bd_design

    puts "=== CH4_DPU_PARAMS ==="
    foreach p {ARCH ARCH_PP ARCH_ICP ARCH_OCP VER_DPU_NUM SFM_ENA URAM_N_USER UBANK_IMG_N UBANK_WGT_N UBANK_BIAS SUM_DSP_NUM SUM_BRAM_N DWCV_ENA POOL_AVERAGE CONV_RELU_ADDON AXI_PROTOCOL HP_DATA_BW S_AXI_CLK_INDEPENDENT} {
        puts "DPU_PARAM $p = [get_property CONFIG.$p [get_bd_cells dpuczdx8g_0]]"
    }
    puts "=== CH4_DFXC_PARAMS ==="
    puts "DFXC_ALL_PARAMS = [get_property CONFIG.ALL_PARAMS [get_bd_cells dfx_controller_0]]"
    puts "=== CH4_ADDR_SEGS ==="
    foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces zynq_ultra_ps_e_0/Data]] {
        puts "PS_SEG $seg offset=[get_property OFFSET $seg] range=[get_property RANGE $seg]"
    }
    foreach sp {dpuczdx8g_0/DPU0_M_AXI_INSTR dpuczdx8g_0/DPU0_M_AXI_DATA0 dpuczdx8g_0/DPU0_M_AXI_DATA1} {
        foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces $sp]] {
            puts "DPU_SEG $sp -> $seg offset=[get_property OFFSET $seg] range=[get_property RANGE $seg]"
        }
    }

    # Generate BD targets so arch.json is emitted immediately!
    generate_target all $top_bd
    puts "CH4_VALIDATE_PASS elapsed_s=[expr {[clock seconds]-$t0}]"
    close_project
}

if {$mode eq "synth" || $mode eq "impl" || $mode eq "bits" || $mode eq "all"} {
    open_project "$dst_dir/ch4_dpu.xpr"
    file mkdir $reports $exports
    set rp "dfx_ch2_i/isp_rp"

    proc run_wait {name {step ""}} {
        set st [clock seconds]
        reset_run $name
        if {$step eq ""} {
            launch_runs $name -jobs 4
        } else {
            launch_runs $name -to_step $step -jobs 4
        }
        wait_on_run $name
        set status [get_property STATUS [get_runs $name]]
        puts "RUN_DONE $name status=$status elapsed_s=[expr {[clock seconds]-$st}]"
        if {![string match "*Complete*" $status]} {
            error "Run $name failed: $status"
        }
    }

    if {$mode eq "synth" || $mode eq "all"} {
        update_compile_order -fileset sources_1
        run_wait synth_1
    }

    if {$mode eq "impl" || $mode eq "all"} {
        # Ensure -bin_file on both runs
        set_property STEPS.WRITE_BITSTREAM.ARGS.BIN_FILE true [get_runs impl_1]
        set_property STEPS.WRITE_BITSTREAM.ARGS.BIN_FILE true [get_runs impl_lowlight]

        run_wait impl_1 write_bitstream
        open_run impl_1
        report_utilization -file "$reports/normal_utilization.rpt"
        report_utilization -pblocks [get_pblocks pblock_isp_rp] -file "$reports/normal_pblock.rpt"
        report_timing_summary -delay_type min_max -report_unconstrained -file "$reports/normal_timing.rpt"
        write_checkpoint -force "$reports/normal_routed.dcp"
        write_hw_platform -fixed -include_bit -force -file "$exports/ch4_dpu_normal.xsa"
        puts "XSA_WRITTEN $exports/ch4_dpu_normal.xsa"
        close_design

        run_wait impl_lowlight write_bitstream
        open_run impl_lowlight
        report_utilization -file "$reports/lowlight_utilization.rpt"
        report_timing_summary -delay_type min_max -report_unconstrained -file "$reports/lowlight_timing.rpt"
        write_checkpoint -force "$reports/lowlight_routed.dcp"
        close_design

        pr_verify -full_check -initial "$reports/normal_routed.dcp" -additional "$reports/lowlight_routed.dcp" \
            -file "$reports/pr_verify.log"
        puts "PR_VERIFY_DONE $reports/pr_verify.log"
    }

    close_project
    puts "CH4_BUILD_DONE mode=$mode elapsed_s=[expr {[clock seconds]-$t0}]"
}
