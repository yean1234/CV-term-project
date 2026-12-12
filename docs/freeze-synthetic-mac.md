# 맥에서 합성 벤치마크 고정하기

검증 A의 합성 데이터(dev 240건, test 480건)를 맥에서 한 번 만들어 파일로 고정하는 절차입니다. 고정한 뒤에는 어느 기기에서 벤치마크를 돌려도 같은 픽셀로 채점합니다.

## 왜 고정하나

- 합성 데이터는 시드(dev 1, test 3)로 만드는데, 시드가 같아도 기기마다 픽셀이 조금 다를 수 있습니다. OpenCV의 블러·nearest 보간과 numpy 난수 스트림은 버전이 바뀌면 결과가 달라질 수 있기 때문입니다.
- 실제로 Windows PC(OpenCV 5.1, numpy 2.4)에서 다시 만들었더니 720건 중 13건은 정답 장식 면적부터 달랐습니다. 그 결과 README 수치 일부가 바뀌었습니다.
  - 검사기 균형 정확도·오탈락·놓침, SSIM 수치: 같음
  - 마스크 SSIM 합격선: 0.510 → 0.445
  - 마스크 SSIM 균형 정확도: 0.815 → 0.833
  - 검사기 AUC: 0.9951 → 0.9950
- 그래서 데모와 발표를 진행할 맥에서 데이터를 한 번 만들어 고정하고, 보고하는 숫자도 그 데이터로 냅니다.
- 고정은 같은 시험지를 쓰게 할 뿐, 합성 데이터가 실제 FLUX 결과와 닮았다는 근거는 아닙니다. 실제 출력과 맞는지는 검증 B(사람 라벨)가 맡습니다.

## 만들어지는 파일

| 파일 | 크기 | 어디에 두나 |
|---|---|---|
| `data/synthetic/synthetic_v1.npz` | 약 76MB | git에 넣지 않음(`.gitignore`). GitHub Release에 첨부 |
| `data/synthetic/synthetic_v1.json` | 1KB | git에 커밋. 내용 해시, 파일 해시, 만든 환경 기록 |

벤치마크 스크립트는 `synthetic_v1.npz`가 있으면 그 파일을 읽고, json의 해시와 맞는지 확인합니다. 파일이 없으면 시드로 새로 만든 뒤 고정본과 해시가 다르면 경고합니다.

## 0. 최신 코드와 환경 준비

```bash
cd <레포 위치>
git pull origin main
python3 run_demo.py --no-open      # 처음이면 .venv를 만들고 패키지를 설치(몇 분). 서버가 뜨면 Ctrl+C
source .venv/bin/activate
python -c "import sys, cv2, numpy; print(sys.version.split()[0], cv2.__version__, numpy.__version__)"
```

마지막 줄의 버전은 json에 자동으로 기록되니 따로 적어 둘 필요는 없습니다. 이후 명령은 모두 `.venv`가 켜진 상태에서 레포 루트에서 실행합니다.

## 1. 이 맥이 README 수치를 낸 환경인지 확인

```bash
python scripts/freeze_synthetic.py --check
```

파일은 쓰지 않고, 새로 만든 데이터의 정답(장식 면적, 이동, 배율)을 커밋된 `results/synthetic/cases.csv`와 비교합니다. 5초쯤 걸립니다.

- **`720/720`이 나오면 경우 A**: 이 맥의 데이터가 README 수치를 낸 데이터와 같습니다.
- **`720/720`보다 작으면 경우 B**: 데이터가 다릅니다. 고정한 뒤 수치를 다시 내야 합니다. Windows PC에서는 `707/720`이었습니다.

## 2. 고정 파일 만들기

```bash
python scripts/freeze_synthetic.py
```

- `data/synthetic/synthetic_v1.npz`와 `synthetic_v1.json`이 생기고, 저장 직후 다시 읽어서 해시를 확인합니다.
- 고정은 한 번만 합니다. 다시 저장하면 압축 파일 안의 시각이 바뀌어 파일 해시도 바뀝니다. 내용 해시는 같습니다. 이미 파일이 있으면 스크립트가 멈추고, 일부러 바꿀 때만 `--force`를 씁니다.

## 3. 고정본으로 벤치마크를 돌리고 비교

```bash
python scripts/run_synthetic_benchmark.py --out /tmp/bench_mac      # 약 2분
python scripts/compare_benchmark.py results/synthetic /tmp/bench_mac
```

첫 줄에 `data: frozen copy synthetic_v1.npz (macOS-…)`가 나오는지 확인합니다. 비교 결과에 따라 다음을 합니다.

**경우 A: `결과: 완전히 같음`**

`results/synthetic/`과 README는 그대로 둡니다. 4단계로 넘어갑니다.

**경우 B: `결과: 다름`**

고정본이 공식 데이터가 되므로 결과를 덮어씁니다.

```bash
python scripts/run_synthetic_benchmark.py    # results/synthetic/ 의 cases.csv, summary.json, 그림을 덮어씀
```

그다음 새 `summary.json`과 콘솔에 나온 조건별 표로 숫자를 고칩니다.

- README "검증 A": 결과 표(균형 정확도, AUC, 오탈락, 놓침), 조건별 탈락 비율 표, 원인 진단 %, 측정 정확도
- README "한계와 범위": 디테일 손실 비교(마스크 SSIM 대 지표)
- Notion "후보 2 개발 결과 쉽게 보기"의 5장 숫자

Windows에서는 검사기 숫자가 거의 그대로였고 마스크 SSIM 쪽만 움직였습니다. 맥에서도 비슷할 것으로 보이지만, 반드시 비교 출력으로 확인합니다. 데모는 SSIM 합격선을 `results/synthetic/summary.json`에서 읽으므로 따로 고칠 것이 없습니다.

## 4. 올리기

### 4-1. 해시 파일과 결과를 커밋

```bash
git status                     # synthetic_v1.npz 가 목록에 없어야 함 (.gitignore)
git add data/synthetic/synthetic_v1.json
git add results/synthetic README.md      # 경우 B일 때만
git commit -m "Freeze synthetic benchmark v1 (made on macOS)"
git push origin main
```

### 4-2. npz를 GitHub Release에 첨부

GitHub CLI(`gh`)가 로그인돼 있으면 다음 명령을 씁니다.

```bash
gh release create synthetic-v1 data/synthetic/synthetic_v1.npz \
  --title "Synthetic benchmark v1" \
  --notes "Validation A data: dev 240 (seed 1), test 480 (seed 3), frozen on macOS. Hashes: data/synthetic/synthetic_v1.json"
```

`gh`가 없으면 웹에서 올립니다. 레포 페이지 → Releases → Draft a new release → 태그 `synthetic-v1` → 파일 첨부 → Publish.

레포가 공개라서 첨부 파일도 공개됩니다. 코드로 그린 합성 스프라이트뿐이라 NDA 에셋은 들어 있지 않지만, 첨부 목록에 다른 파일이 섞이지 않았는지 확인합니다.

## 5. 다른 기기에서 고정본 쓰기

```bash
mkdir -p data/synthetic
curl -L -o data/synthetic/synthetic_v1.npz \
  https://github.com/yean1234/CV-term-project/releases/download/synthetic-v1/synthetic_v1.npz
shasum -a 256 data/synthetic/synthetic_v1.npz     # json의 file_sha256 과 같아야 함
python scripts/run_synthetic_benchmark.py         # 고정본을 자동으로 읽고 내용 해시를 검사
```

Windows에서는 `certutil -hashfile data\synthetic\synthetic_v1.npz SHA256`로 해시를 봅니다. 고정본 없이 새로 만들어 비교만 하려면 `--data generate`를 씁니다.

## 6. 발표 데모 시드 다시 확인

데모의 시뮬레이터도 numpy와 OpenCV로 그리므로, Windows에서 확인한 시드가 맥에서 같은 그림을 낸다는 보장이 없습니다.

```bash
python scripts/check_demo_seeds.py
```

시나리오 다섯 개(장식 많음 → SSIM만 탈락, 영역 넘침 → 지표만 탈락, 이동, 배율, 디테일)가 모두 의도대로 나오는 시드에 `ALL`이 표시됩니다. 그 시드로 `http://127.0.0.1:7860/?seed=N`을 엽니다. Windows에서는 5, 11, 13이었습니다. 하나도 없으면 `--to 50`으로 범위를 넓힙니다.

## 고정한 뒤 지킬 것

- test 세트 결과를 보고 `GateParams` 허용치를 바꾸지 않습니다. 바꿨다면 사후 분석이라고 밝힙니다.
- `structgate/synth.py`나 `sprites.py`를 바꿔 데이터가 달라지면, v1을 덮어쓰지 말고 `structgate/frozen.py`의 `NAME`을 `synthetic_v2`로 올려 새로 고정합니다.
- npz는 git에 커밋하지 않습니다.

## 문제 해결

| 메시지 | 뜻 | 할 일 |
|---|---|---|
| `split 'test' does not match its manifest` | npz와 json이 짝이 안 맞거나 파일이 깨짐 | Release에서 다시 받고 `file_sha256` 확인 |
| `WARNING: differs from the frozen copy` | 고정본 없이 새로 만들었는데 이 기기의 데이터가 고정본과 다름 | 5단계대로 고정본을 받아서 실행 |
| `synthetic_v1.json is missing` | npz만 있고 json이 없음 | `git pull`로 json 받기 |
| `--check`에서 `cases.csv 없음` | 커밋된 결과가 없음 | `git pull` |
