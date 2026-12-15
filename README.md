# JNU_DFXISP_AI — 3장(Vitis AI 양자화·컴파일) · 4장(Vivado DPU 추가 및 XSA 생성)

AMD ZCU104(`DPUCZDX8G`, B4096, 지문 `0x101000056010407`) 기반 **DFXISP** 튜토리얼의 3장·4장 저장소입니다.
- **3장:** Vitis AI 3.5 CPU Docker(`xilinx/vitis-ai-pytorch-cpu:latest`) 안에서 YOLOv8n(3클래스: `person`, `car`, `bicycle`) 학습 데모(20장), 제공 연구 모델(`models/yolov8n/yolov8n.pt`)의 PTQ 양자화·컴파일·호스트 INT8 검증, 그리고 데모 학습 모델의 구조 통과 시험까지 수행합니다.
- **4장:** 2장 B DFX 프로젝트(`JNU_DFXISP_DFX/vivado_workspace/dfx_ch2`)를 복사해 PL 정적 요소에 `DPUCZDX8G`(B4096, 1코어, 지문 `0x101000056010407`)를 추가·배선하고, 새 Normal/Lowlight 부분 `.bin`·`pr_verify` 검증 및 5장(PetaLinux)용 `.xsa`를 생성합니다.

## 구성

```text
JNU_DFXISP_AI/
├── docs/
│   ├── ch3_vitis_ai.pdf              # 3장 튜토리얼 문서 (문서형 PDF)
│   ├── ch3_vitis_ai_slides.pdf       # 3장 튜토리얼 슬라이드 (슬라이드형 PDF)
│   ├── ch4_vivado_dpu.pdf            # 4장 튜토리얼 문서 (문서형 PDF)
│   └── ch4_vivado_dpu_slides.pdf     # 4장 튜토리얼 슬라이드 (슬라이드형 PDF)
├── models/yolov8n/
│   └── yolov8n.pt                    # 제공 연구 모델 (3클래스, 355키, SiLU)
├── arch/
│   └── arch.json                     # ZCU104 DPU 지문 (0x101000056010407)
├── calib/
│   └── calib_list.txt                # 고정 보정 이미지 목록 (128장, LOD 64 + PASCAL 64)
├── train/
│   ├── prepare_demo_data.py          # 학습 20장 + 검증 6장 640×640 stretch 준비
│   ├── train_demo.py                 # 학습 전 동등성 검사 및 CPU 데모 학습
│   ├── run_train.sh                  # prepare|check|train|all 실행 래퍼
│   ├── train_list.txt, val_list.txt  # 고정 데모 목록 (시험 10장 제외)
│   ├── data.yaml                     # 데이터셋 설정 템플릿
│   └── requirements_train.txt        # 학습용 pinned wheel (ultralytics==8.2.103 등)
├── quant/
│   ├── convert_state.py              # state_dict 355키 + Identity 활성화 보존 변환
│   ├── quant.py                      # Vitis AI PTQ 보정(calib) 및 xmodel 내보내기(test)
│   ├── check_xmodel.py               # XIR 지문·서브그래프·Hardswish 경로 검사
│   ├── host_detect.py                # 데모 6장 FP32(SiLU/Hardswish) + INT8 호스트 검출
│   ├── detector_utils.py, measure.py # Pillow 전처리·YOLOv8 후처리·시간/RSS 계측
│   ├── run_quant.sh                  # calib|test|compile|host|all 실행 래퍼
│   └── requirements_quant.txt        # 양자화용 pinned wheel (ultralytics==8.3.0)
├── vivado/                           # 4장: Vivado 실습 파일
│   ├── add_dpu_to_ch4.tcl            # 2B 프로젝트 복사 + DPU 추가·Validate·합성·구현·.xsa (validate|synth|impl)
│   └── verify_ch4.sh                 # 4장 결과 읽기 전용 검증 (PASS/FAIL/미수행)
├── dataset/
│   └── README.md                     # 데이터셋 다운로드 안내 (이미지·라벨은 .gitignore 제외)
├── work/                             # (3장 로컬 전용, 사용자가 생성 — .gitignore 제외)
├── vivado_workspace/                 # (4장 로컬 전용, Vivado 프로젝트 — .gitignore 제외)
└── ip_repo/                          # (4장 로컬 전용, DPUCZDX8G_v4_1_0 를 여기 두거나 DPU_IP_REPO 지정 — .gitignore 제외)
```

> `work/`, `dataset/LOD_test/`, `dataset/PASCAL_test/`는 Git 추적에서 제외됩니다. 호스트 Python에는 `torch`/`ultralytics`를 설치하지 않고 모든 실행을 Docker 컨테이너 내부에서만 수행합니다.

## 시작하기

1. 아래 두 가지 형식 중 편한 문서를 선택해 절차를 따라 진행합니다.
   - **3장 (Vitis AI):** [문서형 PDF](docs/ch3_vitis_ai.pdf) · [슬라이드형 PDF](docs/ch3_vitis_ai_slides.pdf)
   - **4장 (Vivado DPU):** [문서형 PDF](docs/ch4_vivado_dpu.pdf) · [슬라이드형 PDF](docs/ch4_vivado_dpu_slides.pdf)
2. 데이터셋은 [dataset/README.md](dataset/README.md) 안내에 따라 `dataset/LOD_test/`, `dataset/PASCAL_test/`에 두거나 `--dataset <경로>` 인자로 지정합니다.
3. **[3장]** 학습 데모(20장, 절차 익히기용):

```bash
bash train/run_train.sh all --dataset ./dataset
```

4. **[3장]** 제공 모델(`models/yolov8n/yolov8n.pt`) 양자화·컴파일·호스트 INT8 검증:

```bash
bash quant/run_quant.sh all --dataset ./dataset
```

5. **[3장]** 내 모델로 해 보기(선택 — 구조·지문 확인용):

```bash
bash quant/run_quant.sh all --dataset ./dataset --model ./work/train_demo/weights/last.pt --tag demo_trained
```

6. **[4장]** Vivado 2024.1에서 2장 B 프로젝트(`../JNU_DFXISP_DFX/vivado_workspace/dfx_ch2`)를 `Save As`로 복사한 뒤 [docs/ch4_vivado_dpu.pdf](docs/ch4_vivado_dpu.pdf) 절차에 따라 DPU 추가, `arch/arch.json` 지문 대조, 부분 `.bin`·`pr_verify`, `.xsa` 내보내기를 수행합니다. 배치로 재현하려면 [vivado/add_dpu_to_ch4.tcl](vivado/add_dpu_to_ch4.tcl)(경로는 `DFX_REPO`, `DPU_IP_REPO` 환경 변수로 지정), 결과 확인은 `bash vivado/verify_ch4.sh`입니다.

- **대상 컨테이너(3장):** `xilinx/vitis-ai-pytorch-cpu:latest` (Vitis AI 3.5, CPU 전용)
- **대상 도구(4장):** Vivado 2024.1 (Ubuntu PC, `DPUCZDX8G_v4_1_0` IP Repo)
- **보드 필요 여부:** 3장·4장 모두 불필요 (5장은 PC에서 이미지 빌드, 6장은 보드 부팅 및 DPU 추론)

## 전체 튜토리얼 저장소

| 구분 | 내용 | 저장소 |
|---|---|---|
| 전체 안내 | 튜토리얼 목차 및 테스트 데이터셋(`Dataset/`) | [JNU_DFXISP_Tutorials](https://github.com/haengmini/JNU_DFXISP_Tutorials) |
| 1장 | Vitis HLS로 Normal ISP 생성 | [JNU_DFXISP_ISP](https://github.com/haengmini/JNU_DFXISP_ISP) |
| 2장 | DFX 전환 제어 회로와 부분 재구성 통합 | [JNU_DFXISP_DFX](https://github.com/haengmini/JNU_DFXISP_DFX) |
| 3 · 4장 | Vitis AI 양자화·컴파일, Vivado DPU 통합 및 XSA 생성 (현재 저장소) | [JNU_DFXISP_AI](https://github.com/haengmini/JNU_DFXISP_AI) |
| 5장 | 통합 XSA로 PetaLinux 이미지 빌드·패키징 | [JNU_DFXISP_Petalinux](https://github.com/haengmini/JNU_DFXISP_Petalinux) |
