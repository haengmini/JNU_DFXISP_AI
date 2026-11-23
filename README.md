# JNU_DFXISP_AI — 3장. 학습 데모 + Vitis AI 양자화·컴파일

AMD ZCU104(`DPUCZDX8G`, B4096, 지문 `0x101000056010407`) 기반 **DFXISP** 튜토리얼의 3장 저장소입니다.
Vitis AI 3.5 CPU Docker(`xilinx/vitis-ai-pytorch-cpu:latest`) 안에서 YOLOv8n(3클래스: `person`, `car`, `bicycle`) 학습 데모(20장), 제공 연구 모델(`models/yolov8n/yolov8n.pt`)의 PTQ 양자화·컴파일·호스트 INT8 검증, 그리고 데모 학습 모델의 구조 통과 시험까지 수행합니다.

## 구성

```text
JNU_DFXISP_AI/
├── docs/
│   └── ch3_vitis_ai.pdf              # 3장 튜토리얼 문서 (PDF)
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
├── dataset/
│   └── README.md                     # 데이터셋 다운로드 안내 (이미지·라벨은 .gitignore 제외)
└── work/                             # (로컬 전용, 사용자가 생성 — .gitignore 제외)
```

> `work/`, `dataset/LOD_test/`, `dataset/PASCAL_test/`는 Git 추적에서 제외됩니다. 호스트 Python에는 `torch`/`ultralytics`를 설치하지 않고 모든 실행을 Docker 컨테이너 내부에서만 수행합니다.

## 시작하기

1. [docs/ch3_vitis_ai.pdf](docs/ch3_vitis_ai.pdf)를 열고 절차를 따라 진행합니다.
2. 데이터셋은 [dataset/README.md](dataset/README.md) 안내에 따라 `dataset/LOD_test/`, `dataset/PASCAL_test/`에 두거나 `--dataset <경로>` 인자로 지정합니다.
3. 학습 데모(20장, 절차 익히기용):

```bash
bash train/run_train.sh all --dataset ./dataset
```

4. 제공 모델(`models/yolov8n/yolov8n.pt`) 양자화·컴파일·호스트 INT8 검증:

```bash
bash quant/run_quant.sh all --dataset ./dataset
```

5. 내 모델로 해 보기(선택 — 구조·지문 확인용):

```bash
bash quant/run_quant.sh all --dataset ./dataset --model ./work/train_demo/weights/last.pt --tag demo_trained
```

- **대상 컨테이너:** `xilinx/vitis-ai-pytorch-cpu:latest` (Vitis AI 3.5, CPU 전용)
- **보드 필요 여부:** 3장은 불필요 (보드 DPU 추론은 4장에서 진행)
