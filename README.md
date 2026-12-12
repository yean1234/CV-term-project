# 픽셀아트 테마 편집의 원인별 구조 유지 지표

Computer Vision (Fall 2026) term project.

생성 모델(FLUX 등)로 픽셀아트 게임 에셋에 테마(눈, 전구, 장식)를 입힐 때, 원본 구조가 유지됐는지 검사하는 지표입니다. 유사도 숫자 하나를 내는 대신 **무엇이 깨졌는지**를 원인별로 나눠 냅니다. 원인은 본체 이동, 배율 변화, 허용 영역 밖 장식, 윤곽·디테일 손실, 다른 물체로 교체입니다. 수업에서 다룬 기본 CV 기법만 사용합니다.

![examples](results/synthetic/fig_examples.png)

*왼쪽부터 원본, 편집본, 지표 오버레이. 하늘색은 장식, 자홍색은 영역 넘침, 빨강은 사라진 원본 윤곽, 흰 선은 정렬된 원본 실루엣, 노란 선은 장식 허용 영역입니다.*

## 왜 필요한가

- 테마를 입히면 본체가 1~2px 밀리거나 커지거나 다른 물체로 바뀌는 경우가 생깁니다. 픽셀아트에서는 1px 밀림도 결함입니다.
- SSIM 같은 기존 구조 지표는 "얼마나 달라졌나"만 잽니다. 테마 편집에는 바뀌어야 하는 것(장식)과 바뀌면 안 되는 것(본체)이 섞여 있습니다. 그래서 장식을 많이 얹은 정상 결과는 낮은 점수를 받고, 본체만 조금 밀린 불량 결과는 높은 점수를 받을 수 있습니다.
- SSIM으로 걸러내더라도 탈락 이유를 알 수 없습니다. 그래서 다시 생성할지, 위치만 맞출지, 넘친 부분만 자를지 정할 수 없습니다.

## 방법 (수업 기법 대응)

| 질문 | 기법 | 수업 주제 |
|---|---|---|
| 본체가 밀렸나·커졌나 | ORB 특징점 + RANSAC 유사변환, 다중 배율 template matching, 변환 없음 세 후보 중 잔차가 가장 작은 것 | Image transformation, Object detection |
| 새로 그려진 장식은 어디인가 | 정렬한 원본과의 Lab 차영상 → threshold → morphology(open/close) | Background subtraction, Image segmentation |
| 장식이 허용 영역을 넘었나 | 원본 실루엣을 dilation한 영역 밖의 장식 면적 | Image segmentation |
| 윤곽이 유지됐나 | 장식이 가리지 않은 원본 Canny edge의 재현율 | Line/edge detection |
| 디테일이 유지됐나 | 아트 픽셀 격자로 줄인 뒤 Laplacian 에너지 비율 | Image transformation |
| 다른 물체로 바뀌었나 | 최적 정렬 후에도 바뀐 본체 면적 비율 | Background subtraction |
| 색 (보조 지표, 판정 미사용) | HSV hue-saturation histogram 비교 | Image retrieval |

- 모든 허용치는 **아트 픽셀 단위**로 정의합니다(이동 0.5 아트px, 배율 4%, 넘침 3% 등). 아트 픽셀 크기는 원본에서 자동 추정하므로 1배, 2배, 4배 렌더링에 같은 지표를 쓸 수 있습니다.
- 이동은 물체의 접지점(바닥 중앙)에서 잽니다. 바닥을 기준으로 커진 경우는 "이동"이 아니라 "배율"로 분류됩니다.
- 정렬은 후보 셋(identity, ORB+RANSAC, template) 중 본체 안 Lab 잔차 중앙값이 가장 작은 것을 고릅니다. 중앙값을 쓰므로 장식이 일부 덮어도 영향이 적습니다.

코드: [`structgate/gate.py`](structgate/gate.py). 단계별 중간 결과 그림은 [`structgate/steps.py`](structgate/steps.py)가 그립니다(판정은 `gate.analyze` 그대로).

## 검증 A: 정답을 아는 합성 편집

- **데이터**: 코드로 직접 그린 픽셀아트 스프라이트 8종(나무, 집, 노점, 분수, 바위, 가로등, 상자, 통)에 테마 장식(쌓인 눈, 전구줄, 오너먼트)을 4단계 양으로 얹었습니다. 여기에 결함 6종을 주입했습니다.
  - 결함: 이동 1~3 아트px, 배율 ±7~20%, 영역 넘침, 다른 물체로 교체, 같은 실루엣에 질감만 교체, 디테일 손실
- **재생성 잡음**: 생성기가 이미지 전체를 다시 그리는 것을 흉내 내려고 모든 편집본에 블러, 색 드리프트, 노이즈, 배경 틴트를 넣었습니다.
- **데이터 고정**: 같은 시드라도 OpenCV·numpy 버전에 따라 픽셀이 조금 달라질 수 있어서, 데이터를 한 번 만들어 파일로 고정합니다([절차](docs/freeze-synthetic-mac.md)). 벤치마크 스크립트는 고정 파일(`data/synthetic/synthetic_v1.npz`)이 있으면 그것을 읽고, 없으면 시드로 새로 만든 뒤 고정본과 해시가 다르면 경고합니다.
- **공정성**: 지표의 임계값은 도메인 정의로 고정했습니다. SSIM의 임계값은 dev 세트(240건)에서 최적값을 찾아 적용했으므로 SSIM에 유리한 조건입니다. 보고하는 test 세트(480건, 시드 3)는 개발 중에 한 번도 보지 않았습니다.

### 결과 (test 480건: 정상 240, 결함 240)

| | 균형 정확도 | ROC AUC | 정상 편집 오탈락 | 결함 놓침 |
|---|---|---|---|---|
| **원인별 지표 (ours)** | **0.960** | **0.995** | **1.7%** | **6.3%** |
| 마스크 SSIM (실루엣 안쪽만) | 0.815 | 0.864 | 17.5% | 19.6% |
| SSIM | 0.735 | 0.811 | 18.3% | 34.6% |

![roc](results/synthetic/fig_roc.png)

조건별 탈락 비율입니다. 정상 편집 행은 낮을수록, 결함 행은 높을수록 좋습니다.

| 조건 | 지표 | SSIM | 마스크 SSIM |
|---|---|---|---|
| 정상, 장식 없음 | 5% | 2% | 0% |
| 정상, 장식 적음 | 2% | 5% | 2% |
| 정상, 장식 보통 | 0% | 17% | 8% |
| **정상, 장식 많음** | **0%** | **50%** | **60%** |
| 이동 | 100% | 95% | 100% |
| 배율 | 100% | 75% | 100% |
| **영역 넘침** | **100%** | **28%** | **5%** |
| 다른 물체로 교체 | 100% | 93% | 100% |
| 질감 교체 | 98% | 70% | 100% |
| **디테일 손실** | **65%** | 33% | **78%** |

- **가설 확인**: SSIM은 장식 양과 결함을 섞습니다. 장식을 많이 얹은 정상 편집의 절반 이상을 탈락시키고, 실루엣 밖으로 넘친 장식은 거의 못 잡습니다(마스크 SSIM은 실루엣 안만 보므로 구조적으로 못 잡습니다). 아래 그림에서 SSIM 축은 정상(초록)과 결함이 겹치고, 지표 축은 둘이 분리됩니다.
- **원인 진단**: 지표가 잡은 결함의 96%에서 1순위 원인이 주입한 결함과 일치했습니다([`cause_confusion.csv`](results/synthetic/cause_confusion.csv)).
- **측정 정확도**: 이동 오차는 평균 0.07 아트px(90분위 0.25), 배율 오차는 평균 0.0012입니다. "1px 밀림"을 잴 수 있는 정밀도입니다.

![decoration vs score](results/synthetic/fig_decoration_vs_score.png)
![measurement](results/synthetic/fig_measurement.png)

## 실제 FLUX/Qwen 출력에서의 동작

캡스톤의 테마 편집 결과 8쌍(나무, 분수, 노점, 건물 × FLUX, Qwen)에 지표를 적용했습니다. 원본 에셋에 NDA가 걸려 있을 수 있어서 이미지와 결과는 공개 레포에 올리지 않았습니다(`private/`는 `.gitignore`에 포함). 숫자만 적습니다.

| 쌍 | 지표 판정 | SSIM | 비고 |
|---|---|---|---|
| 나무 FLUX | 통과 | 0.94 | 눈·전구만 추가, 본체 유지 |
| 분수 FLUX | **탈락: 이동+배율** | 0.77 | 분수가 약 11% 커지고 접지점이 10 아트px 밀림. 눈으로는 놓치기 쉬운 결함 |
| 노점 FLUX | 통과 | 0.86 | 차양 전체를 눈이 덮음(본체 변화 52%), 기둥은 유지 |
| 건물 FLUX | 통과 | **0.52** | 눈·전구·리스만 추가. SSIM 기준이면 탈락했을 정상 편집 |
| 나무·분수 Qwen | 탈락: 교체 | 0.40 | 확대·잘림으로 다른 구도가 됨 |
| 노점 Qwen | 탈락: 교체 | 0.70 | 다른 물체로 바뀜 |
| 건물 Qwen | 탈락: 영역 넘침 | 0.34 | 확대되어 다시 그려짐. 원인 이름은 부정확(아래 한계 참고) |

## 한계와 범위

- **의미는 못 봅니다.** 색, 선, 실루엣 같은 낮은 수준의 구조만 봅니다. 실루엣은 같은데 다른 물체로 읽히는 경우나, 장식이 테마처럼 보이는지는 판단하지 못합니다.
- **디테일 손실을 장식이 가립니다.** 장식이 없으면 디테일 손실의 93%를 잡지만, 장식이 섞이면 25~50%로 떨어집니다. 장식이 자체 디테일을 더해 손실을 상쇄하기 때문입니다. 이 경우에는 마스크 SSIM이 더 낫습니다(78% 대 65%). 실제 파이프라인이라면 두 지표를 함께 쓰는 편이 맞습니다.
- **원본과 같은 색의 장식은 차영상에 안 잡힙니다.** 장식 분할의 정답 대비 IoU는 0.38(재현율 0.57)에 그칩니다. 판정에 쓰는 면적 비율은 정답과 비슷하게 나오지만, 장식 위치를 정확히 오려 내는 용도로는 부족합니다.
- **큰 구도 변화는 원인 이름이 틀립니다.** 배율 탐색 범위(0.8~1.25배)를 넘는 확대·크롭은 "교체"나 "넘침"으로 분류됩니다. 탈락 판정 자체는 맞습니다.
- **합성 결함은 제가 정의한 분포입니다.** 결함 종류와 크기를 직접 정했으므로 합성 점수는 실제보다 높게 나올 수 있습니다. 사람 판단과 맞는지는 검증 B에서 따로 확인해야 합니다.
- **FLUX 출력으로만 확인했습니다.** 다른 생성 모델에서도 통하는지는 확인하지 못했습니다. 특징점이 적은 작은 에셋은 ORB 대신 덜 정밀한 template matching으로 넘어갑니다. 합성 데이터에서는 드물었지만(정상·이동·배율 320건 중 6건), 실제 작은 아이콘에서는 더 잦을 수 있습니다.

## 검증 B: 사람 블라인드 라벨 (예정)

FLUX 출력 104장의 블라인드 라벨로 SSIM, 마스크 SSIM, 지표의 ROC AUC를 비교합니다. AUC 차이의 bootstrap 95% 신뢰구간도 함께 냅니다.

```bash
# pairs.csv: original,edited,label(ok/bad)[,name]
python scripts/run_pairs.py --pairs path/to/pairs.csv --out private/human
```

- 결과 해석: SSIM이 사람 라벨과 잘 안 맞으면 원인별 지표가 필요하다는 주장이 섭니다. SSIM이 이미 잘 맞으면 이 지표의 가치를 "걸러내기"가 아니라 "원인 진단"으로 낮춰 말합니다.

## 웹 데모

이미지와 프롬프트를 넣으면 편집 모델이 테마를 입히고, 그 결과를 SSIM과 원인별 지표로 채점합니다.

![demo](docs/demo.png)

```bash
python run_demo.py
```

첫 실행 때 `.venv`를 만들고 패키지를 설치합니다(몇 분). 끝나면 브라우저에 `http://127.0.0.1:7860`이 열립니다. Python 3.9 이상이 필요하고, 종료는 Ctrl+C입니다.

가상환경을 직접 관리한다면 `pip install -r requirements-demo.txt` 후 `python -m demo`로 실행합니다. 포트는 `--port 8000`으로 바꿉니다.

결과 화면은 편집본, SSIM(점수와 SSIM 맵), 원인별 지표(원인마다 허용치 대비 막대, 편집본 위 오버레이) 세 열입니다. 맨 위 줄에 두 판정이 같은지 다른지가 나옵니다.

그 아래 "단계별로 보기"는 지표가 판정까지 거친 단계를 그 쌍의 중간 결과로 보여줍니다. 0 준비(Lab 거리, 아트 픽셀), 1 ORB 매칭, 2 정렬, 3 차영상과 임계값, 4 morphology와 허용 영역, 5 Canny, 6 Laplacian, 7 판정 순서이고, 탭마다 해당 코드 줄(`structgate/gate.py`)이 붙어 있습니다. 탭에서 ← → 키로 넘깁니다.

시뮬레이터는 누를 때마다 장식을 무작위로 그립니다. 주소에 `?seed=5`처럼 시드를 붙이면 같은 그림이 다시 나옵니다.

### 모델

| 선택지 | 모델 | 준비물 |
|---|---|---|
| FLUX.2 klein 4B | Hugging Face Space `black-forest-labs/FLUX.2-klein-4B` (Apache-2.0) | 없음 |
| Qwen-Image-Edit | Hugging Face Space `Qwen/Qwen-Image-Edit` (Apache-2.0) | 없음 |
| FLUX.1 Kontext dev | Hugging Face Space `black-forest-labs/FLUX.1-Kontext-Dev` (비상업 라이선스) | 없음 |
| 로컬 모델 | `DEMO_LOCAL_MODEL` (기본 `timbrooks/instruct-pix2pix`) | torch, diffusers |
| 시뮬레이터 | 모델 아님. 합성 벤치마크의 장식·결함 생성기 | 없음 |

전부 무료입니다.

- Space 세 개는 각 모델의 공식 데모 Space를 Gradio API로 호출합니다. [ZeroGPU 한도](https://huggingface.co/docs/hub/spaces-zerogpu)가 걸려 있어서 토큰 없이는 IP당 하루 GPU 2분, 무료 계정 토큰을 넣으면 하루 5분입니다. 한 장에 수십 초를 쓰므로 하루에 몇 장 정도입니다. 학교망은 IP를 같이 써서 토큰 없는 한도가 이미 차 있을 수 있습니다.
- 토큰은 화면에 넣거나 레포 루트 `.env`에 `HF_TOKEN=hf_...`로 적습니다. `.env`는 커밋되지 않습니다.
- Space를 쓰면 이미지가 Hugging Face 서버로 나갑니다. NDA가 걸린 에셋은 로컬 모델이나 편집본 채점을 쓰세요. 데모 서버는 올린 이미지를 저장하지 않습니다.
- 로컬 모델은 `pip install -r requirements-demo-local.txt` 후에 쓸 수 있습니다. `DEMO_LOCAL_MODEL`에 diffusers 형식 편집 모델 id를 넣으면 그 모델로 바뀝니다(GPU 필요). 기본값 InstructPix2Pix는 CPU에서도 돌지만 한 장에 몇 분 걸리고 픽셀아트를 잘 못 지킵니다.
- 시뮬레이터는 프롬프트에서 눈, 전구, 오너먼트와 양을 뜻하는 단어만 읽어서 규칙으로 그립니다. 이동, 확대, 영역 넘침, 디테일 뭉갬을 일부러 넣을 수 있어서 모델 없이도 두 채점이 갈리는 경우를 볼 수 있습니다.

### 편집본 채점

화면 위쪽에서 "편집본 채점"을 고르면 모델을 부르지 않고 채점만 합니다. 원본과 이미 만들어 둔 편집본을 한 장씩 올립니다. 횟수 제한이 없어서 Space 한도를 다 썼을 때 쓰면 됩니다.

편집본은 원본과 구도가 같아야 합니다. 크기가 다르면 원본 크기로 맞추고, 편집본 배경이 투명하면 원본 배경색으로 채웁니다.

### 모델에 보내는 방식

편집 모델은 1메가픽셀 근처에서 동작해서 에셋을 그대로 보내지 않습니다. 정사각 캔버스 가운데에 놓고 정수 배율 nearest-neighbor로 1024×1024까지 키워서 보내고, 결과는 같은 배율의 면적 평균으로 줄여 원본 크기로 되돌립니다. 이 왕복은 픽셀 단위로 원본과 같습니다(`tests/test_demo.py`). 따라서 지표에 잡히는 이동과 배율은 모델이 만든 것입니다. 프롬프트 뒤에는 모양, 크기, 위치, 배경을 유지하라는 영어 문장을 붙이며 화면에서 끌 수 있습니다.

### SSIM 값

SSIM은 `skimage.metrics.structural_similarity`가 내는 값 그대로입니다(그레이스케일, `data_range=255`, 기본 7×7 윈도우). 마스크 SSIM은 같은 함수의 픽셀별 SSIM 맵을 원본 실루엣 안에서 평균한 값입니다. 여기서 정한 것은 통과 기준뿐이고, 검증 A의 dev 세트에서 SSIM에 가장 유리하게 맞춘 값(0.90, 마스크 0.51)입니다.

## 실행

```bash
pip install -r requirements.txt
python scripts/run_synthetic_benchmark.py          # 검증 A (약 2분), results/synthetic/ 생성
python scripts/run_pairs.py --pairs pairs.csv      # 실제 쌍 판정 + 라벨이 있으면 검증 B
```

```python
from structgate import analyze
res = analyze(original_rgb, original_mask, edited_rgb)
res.passed, res.primary_reason, res.reasons    # False, 'shift', ['shift', 'scale']
res.shift_artpx, res.scale, res.overflow_ratio  # 원인별 수치
```

## 구조

```
structgate/
  gate.py        원인별 지표 (정렬, 장식 분할, 넘침, 윤곽, 디테일, 교체)
  baselines.py   SSIM, 마스크 SSIM
  sprites.py     절차적 픽셀아트 스프라이트 (외부 에셋 없음)
  synth.py       합성 테마 편집 + 결함 주입 (정답 포함)
  viz.py         판정 오버레이
scripts/
  run_synthetic_benchmark.py   검증 A
  run_pairs.py                 실제 쌍 판정, 검증 B
demo/
  server.py      FastAPI 앱 (/api/config, /api/sample, /api/edit)
  editors.py     편집 모델 연결 (Hugging Face Space, 로컬 diffusers)
  pipeline.py    모델 입출력 프레이밍, SSIM·지표 채점, 오버레이 생성
  simulator.py   규칙 기반 시뮬레이터 (모델 아님)
  static/        화면 (빌드 단계 없는 HTML/CSS/JS)
tests/test_demo.py             데모 스모크 테스트
results/synthetic/             검증 A 결과 (표, 그림, 사례별 CSV)
```
