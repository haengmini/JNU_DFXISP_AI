#!/usr/bin/env bash
# =============================================================================
# verify_ch4.sh -- 4장 (Vivado DPU 추가 + XSA 생성) 작업 결과 읽기 전용 검증
#
# 사용법 (기본 경로: JNU_DFXISP_AI/vivado_workspace/ch4_dpu):
#   bash vivado/verify_ch4.sh        (JNU_DFXISP_AI 저장소 루트에서)
#
# 옵션:
#   bash .../verify_ch4.sh --proj <CH4_PROJECT_DIR>
#
# 주의: 이 스크립트는 어떤 파일도 생성·수정·삭제하지 않는다 (읽기 전용).
# =============================================================================
set -u

AI_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DFX_REPO="${DFX_REPO:-$(dirname "$AI_REPO")/JNU_DFXISP_DFX}"
AI_ARCH="${AI_REPO}/arch/arch.json"
PROJ_DIR="${AI_REPO}/vivado_workspace/ch4_dpu"
EXPECTED_FP="0x101000056010407"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --proj) PROJ_DIR="$2"; shift 2 ;;
    -h|--help) echo "Usage: $0 [--proj <ch4_dpu_project_dir>]"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

python3 - "$AI_REPO" "$PROJ_DIR" "$AI_ARCH" "$EXPECTED_FP" <<'PY'
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

repo = Path(sys.argv[1])
proj = Path(sys.argv[2])
ai_arch = Path(sys.argv[3])
exp_fp = sys.argv[4]

counts = {"PASS": 0, "FAIL": 0, "미수행": 0}


def report(label: str, status: str, detail: str) -> None:
    counts[status] = counts.get(status, 0) + 1
    print(f"[{status:^4}] {label}: {detail}")


print("=========================================================================")
print(" 4장 (Vivado DPU 추가 + XSA 생성) 작업 결과 검증 (읽기 전용)")
print(f" - 저장소 경로   : {repo}")
print(f" - 프로젝트 경로 : {proj}")
print(f" - 기대 DPU 지문 : {exp_fp}")
print("=========================================================================")

bd_files = sorted(proj.glob("*.srcs/sources_1/bd/*/*.bd")) if proj.exists() else []
top_bd = next((p for p in bd_files if p.name not in ("isp_rp.bd", "isp_rp_lowlightISP.bd")), None)

# 1. DPU IP VLNV 및 핵심 파라미터 (BD + XCI)
if not proj.exists() or top_bd is None:
    report("1. DPU IP·파라미터", "미수행", f"BD 없음 ({proj})")
    report("2. DPU 연결·주소맵", "미수행", f"BD 없음 ({proj})")
    report("3. arch.json 지문 대조", "미수행", f"BD 없음 ({proj})")
    report("4. DFXC 설정 유지", "미수행", f"BD 없음 ({proj})")
else:
    bd = json.loads(top_bd.read_text())
    comps = bd["design"]["components"]
    dpu_comp = comps.get("dpuczdx8g_0")
    xci_list = sorted(top_bd.parent.glob("ip/*_dpuczdx8g_0_0/*_dpuczdx8g_0_0.xci"))
    if dpu_comp is None or not xci_list:
        report("1. DPU IP·파라미터", "FAIL", f"dpuczdx8g_0={dpu_comp is not None}, xci={len(xci_list)}")
    else:
        vlnv = dpu_comp.get("vlnv", "")
        xci = json.loads(xci_list[0].read_text())
        cp = xci["ip_inst"]["parameters"]["component_parameters"]
        def val(k):
            arr = cp.get(k, [])
            return str(arr[0].get("value", "")) if arr else ""
        checks = {
            "ARCH": "4096",
            "VER_DPU_NUM": "1",
            "SFM_ENA": "0",
            "URAM_N_USER": "46",
            "UBANK_WGT_N": "17",
            "UBANK_BIAS": "1",
            "SUM_DSP_NUM": "710",
            "SUM_BRAM_N": "82.5",
            "DWCV_ENA": "1",
            "POOL_AVERAGE": "1",
            "CONV_RELU_ADDON": "3",
            "AXI_PROTOCOL": "1",
            "HP_DATA_BW": "128",
            "S_AXI_CLK_INDEPENDENT": "1",
        }
        bad = [f"{k}={val(k)}(기대 {v})" for k, v in checks.items() if val(k) != v]
        img_n = val("UBANK_IMG_N")
        if img_n not in ("5", "5.0"):
            bad.append(f"UBANK_IMG_N={img_n}(기대 5)")
        if vlnv != "xilinx.com:ip:dpuczdx8g:4.1":
            bad.append(f"vlnv={vlnv}")
        if not bad:
            report(
                "1. DPU IP·파라미터",
                "PASS",
                "dpuczdx8g:4.1, B4096, 1코어, SFM=0, URAM=46(5/17/1), DSP=710, BRAM=82.5, DWCV/AVG/ReLU6/HP128 일치",
            )
        else:
            report("1. DPU IP·파라미터", "FAIL", ", ".join(bad))

    # 2. DPU 연결 및 제어 주소 0xA1000000
    needed_cells = ["clk_wiz_0", "rst_dpu_600M", "rst_dpu_300M", "smc_dpu_instr", "smc_dpu_data0", "smc_dpu_data1", "xlconcat_0"]
    miss_cells = [c for c in needed_cells if c not in comps]
    raw_bd = top_bd.read_text()
    has_a100 = bool(re.search(r"0x0*A1000000", raw_bd, re.IGNORECASE)) and bool(
        re.search(r"(0x0*1000000|16M)", raw_bd, re.IGNORECASE)
    )
    has_hpc0 = "HPC0_DDR_LOW" in raw_bd
    has_hp1 = "HP1_DDR_LOW" in raw_bd
    has_hp2 = "HP2_DDR_LOW" in raw_bd
    if not miss_cells and has_a100 and has_hpc0 and has_hp1 and has_hp2:
        report("2. DPU 연결·주소맵", "PASS", "clk_wiz_0/rst600·300/smc 3개/xlconcat_0, S_AXI=0xA1000000(16M), HPC0/HP1/HP2 DDR 매핑 일치")
    else:
        report("2. DPU 연결·주소맵", "FAIL", f"miss={miss_cells}, a100={has_a100}, hpc0={has_hpc0}, hp1={has_hp1}, hp2={has_hp2}")

    # 3. arch.json 지문 대조
    gen_archs = sorted(proj.glob("*.gen/sources_1/bd/*/ip/*_dpuczdx8g_0_0/arch.json"))
    if not gen_archs:
        report("3. arch.json 지문 대조", "미수행", "생성된 arch.json 없음 (generate_target 또는 synth 필요)")
    else:
        g_fp = json.loads(gen_archs[0].read_text()).get("fingerprint")
        a_fp = json.loads(ai_arch.read_text()).get("fingerprint") if ai_arch.is_file() else None
        if g_fp == exp_fp and g_fp == a_fp:
            report("3. arch.json 지문 대조", "PASS", f"생성 arch.json == 3장 arch.json == {exp_fp}")
        else:
            report("3. arch.json 지문 대조", "FAIL", f"gen={g_fp}, ch3={a_fp}, expected={exp_fp}")

    # 4. DFXC 설정 유지
    dfxc_xcis = sorted(top_bd.parent.glob("ip/*_dfx_controller_0_0/*_dfx_controller_0_0.xci"))
    if not dfxc_xcis:
        report("4. DFXC 설정 유지", "FAIL", "dfx_controller_0 XCI 없음")
    else:
        dtxt = dfxc_xcis[0].read_text()
        ok_rm0 = "1887436800" in dtxt or "0x70800000" in dtxt.lower()
        ok_rm1 = "1889533952" in dtxt or "0x70a00000" in dtxt.lower()
        ok_trig = "0 RM_0 1 RM_1" in dtxt or ("0 RM_0" in dtxt and "1 RM_1" in dtxt)
        ok_soe = "SHUTDOWN_ON_ERROR 1" in dtxt
        ok_por = bool(re.search(r"\bHAS_POR_RM\s+(1|true)\b", dtxt, re.I))
        if ok_rm0 and ok_rm1 and ok_trig and ok_soe and ok_por:
            report("4. DFXC 설정 유지", "PASS", "RM_0=0x70800000, RM_1=0x70A00000, TRIGGER_TO_RM={0 RM_0 1 RM_1}, SHUTDOWN_ON_ERROR=1, HAS_POR_RM=1 유지")
        else:
            report("4. DFXC 설정 유지", "FAIL", f"rm0={ok_rm0}, rm1={ok_rm1}, trig={ok_trig}, soe={ok_soe}, por_rm={ok_por}")

# 5. Normal / Lowlight 부분 .bin 및 pr_verify (DPU 추가 후 새로 생성된 산출물 기준)
impl_norm = proj / "ch4_dpu.runs/impl_1"
impl_low = proj / "ch4_dpu.runs/impl_lowlight"
pr_log = proj / "reports/pr_verify.log"
bd_mtime = top_bd.stat().st_mtime if top_bd is not None else 0.0
if not proj.exists() or not pr_log.is_file():
    report("5. 부분 .bin·pr_verify", "미수행", "DPU 통합 후 pr_verify.log 없음 (구현 미완료)")
else:
    n_bins = [p for p in sorted(impl_norm.glob("*_partial.bin")) if p.stat().st_mtime >= bd_mtime] if impl_norm.exists() else []
    l_bins = [p for p in sorted(impl_low.glob("*_partial.bin")) if p.stat().st_mtime >= bd_mtime] if impl_low.exists() else []
    pr_ok = "are compatible" in pr_log.read_text(errors="replace")
    if n_bins and l_bins and pr_ok:
        report("5. 부분 .bin·pr_verify", "PASS", f"Normal({n_bins[0].stat().st_size} B), Lowlight({l_bins[0].stat().st_size} B), pr_verify 'are compatible'")
    else:
        report("5. 부분 .bin·pr_verify", "FAIL", f"fresh_norm_bin={len(n_bins)}, fresh_low_bin={len(l_bins)}, pr_ok={pr_ok}")

# 6. .xsa 존재 및 내용 (hwh/bit 포함)
xsas = sorted(proj.glob("exports/*.xsa")) + sorted(proj.glob("*.xsa")) if proj.exists() else []
if not xsas:
    report("6. .xsa (hwh/bit 포함)", "미수행", ".xsa 파일 없음")
else:
    xsa = xsas[0]
    try:
        with zipfile.ZipFile(xsa) as zf:
            names = zf.namelist()
        hwhs = [n for n in names if n.endswith(".hwh")]
        bits = [n for n in names if n.endswith(".bit")]
        if hwhs and bits:
            report("6. .xsa (hwh/bit 포함)", "PASS", f"{xsa.name} ({xsa.stat().st_size} B): hwh={len(hwhs)}, bit={len(bits)}")
        else:
            report("6. .xsa (hwh/bit 포함)", "FAIL", f"{xsa.name}: hwh={len(hwhs)}, bit={len(bits)}")
    except Exception as e:
        report("6. .xsa (hwh/bit 포함)", "FAIL", f"{xsa.name} 열기 실패: {e}")

# 7. 문서 금지 용어 0건
pdf_path = repo / "docs/ch4_vivado_dpu.pdf"
readme_path = repo / "README.md"
hits = []
if readme_path.is_file():
    rtxt = readme_path.read_text(errors="replace")
    if "정적 영역" in rtxt:
        hits.append("README.md:정적 영역")
    if re.search(r"golden", rtxt, re.IGNORECASE):
        hits.append("README.md:golden")
if not pdf_path.is_file():
    report("7. 금지 용어 0건", "미수행", "docs/ch4_vivado_dpu.pdf 없음")
else:
    proc = subprocess.run(["pdftotext", str(pdf_path), "-"], capture_output=True, text=True)
    if proc.returncode == 0:
        ptxt = proc.stdout
        if "정적 영역" in ptxt:
            hits.append("docs/ch4_vivado_dpu.pdf:정적 영역")
        if re.search(r"golden", ptxt, re.IGNORECASE):
            hits.append("docs/ch4_vivado_dpu.pdf:golden")
    else:
        hits.append("pdftotext_failed")
    if not hits:
        report("7. 금지 용어 0건", "PASS", "docs/ch4_vivado_dpu.pdf 및 README.md에서 '정적 영역'/'golden' 0건")
    else:
        report("7. 금지 용어 0건", "FAIL", ", ".join(hits))

# 8. Git 추적 이미지 0개 (HLS ip_repo 기본 logo.png 제외)
git_ls = subprocess.run(["git", "-C", str(repo), "ls-files"], capture_output=True, text=True)
if git_ls.returncode != 0:
    report("8. 추적 이미지 0개", "FAIL", "git ls-files 실행 실패")
else:
    img_exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif")
    tracked = [
        f for f in git_ls.stdout.splitlines()
        if (f.lower().endswith(img_exts) or "annotated" in f.lower())
        and not f.endswith("/misc/logo.png")
    ]
    if not tracked:
        report("8. 추적 이미지 0개", "PASS", "Git 추적 데이터셋·주석·스크린샷 이미지 0개")
    else:
        report("8. 추적 이미지 0개", "FAIL", f"추적된 이미지 {len(tracked)}개: {tracked[:5]}")

print("-------------------------------------------------------------------------")
print(f"요약: PASS={counts['PASS']}, FAIL={counts['FAIL']}, 미수행={counts['미수행']}")
print("=========================================================================")
sys.exit(1 if counts["FAIL"] > 0 else 0)
PY
