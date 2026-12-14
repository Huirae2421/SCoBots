# SCoBots-Pong — 강화학습 에이전트의 '지름길 학습' 재현 및 분석

> 개념 병목(Concept Bottleneck) 기반 강화학습 에이전트가 Pong에서 보이는 **목표 오정렬(지름길) 현상**을 재현하고, 그 원인과 교정 효과를 분석하는 프로젝트

---

## 프로젝트 소개

**SCoBots-Pong**은 NeurIPS 2024 논문 *"Interpretable Concept Bottlenecks to Align Reinforcement Learning Agents"* (Delfosse et al.)의 핵심 발견인 **Pong 지름길(shortcut) 학습**을 CPU 환경에서 재현하고 확장한 프로젝트입니다.

Pong에서 내장 상대(적) AI는 공을 따라다니기 때문에, **적 패들의 위치가 공의 위치를 거의 그대로 대신**합니다. 그 결과 에이전트는 정작 봐야 할 **공 대신 '적 패들'을 보고** 플레이하는 오정렬을 학습합니다. 표준 Pong 점수만 보면 멀쩡해 보이지만, 적을 없애면 무너지는 숨은 결함입니다.

논문의 교정법은 단순합니다 — **적 객체를 아예 제거**하면 에이전트는 공을 추적할 수밖에 없습니다. 본 프로젝트는 **적을 포함한 에이전트(A)** 와 **적을 제거한 에이전트(B)** 를 각각 학습해, 지름길의 존재·원인·교정 효과를 **점수 / 결정트리 / 상관분석 / 개입실험**으로 검증합니다.

또한 확장으로는 적을 제거한 B가 **공이 내 쪽으로 올 때 멈추는 적(LazyEnemy, HackAtari)** 에서도 점수가 떨어지는 원인을 분석하고, 학습 상대를 섞은 에이전트(C·D·D2)로 고치기를 시도했습니다. 추가 확장에서는 무너지는 에이전트의 습관이 **공을 패들 아래쪽 끝으로 받아치는 '끝 치기'** 임을 행동 지표로 찾고, 그 공을 직접 막는 개입 실험과 그 공이 쉬운 득점이 되지 않게 한 학습 상대(에이전트 E)로 확인했습니다. 결과는 [`project2/EXTENSION_RESULTS.md`](project2/EXTENSION_RESULTS.md)에 정리했습니다.

외부 LLM·GPU 없이 CPU만으로 로컬(WSL2)에서 실행됩니다.

---

## 선정 논문과 원본 저장소

| 구분 | 내용 |
|---|---|
| 주제 | 강화학습 · 설명 가능한 강화학습(XRL) · 지름길 학습 |
| 서베이 논문 | S. Milani, N. Topin, M. Veloso, F. Fang, "Explainable Reinforcement Learning: A Survey and Comparative Review," *ACM Computing Surveys*, 2024 ([arXiv:2202.08434](https://arxiv.org/abs/2202.08434)) |
| 구현체 논문 | Q. Delfosse et al., "Interpretable Concept Bottlenecks to Align Reinforcement Learning Agents," *NeurIPS*, 2024 ([arXiv:2401.05821](https://arxiv.org/abs/2401.05821)) |
| 원본 저장소 | [k4ntz/SCoBots](https://github.com/k4ntz/SCoBots) (MIT License) |
| 함께 쓴 도구 | [OCAtari](https://github.com/k4ntz/OC_Atari) (객체 추출), [HackAtari](https://github.com/k4ntz/HackAtari) (게임 변형: NoEnemy · LazyEnemy) |

---

## 주요 내용

- **에이전트 2종 × 3시드 학습**: A(적 포함) / B(적 제거)를 각각 seed 0·16·32로 20M 스텝 학습 (PPO)
- **표준 Pong 재현**: 두 에이전트 점수가 논문 Table 1 범위 안에 들어오는지 검증
- **지름길 증명(개입실험)**: 관측에서 적 피처만 중립화했을 때 A가 붕괴하는지 측정
- **결정트리 해석(VIPER)**: 학습된 정책을 결정트리로 증류해, **트리가 적 위치로 분기**하는지 확인
- **상관 분석**: 적 패들 ↔ 공의 수직위치 상관계수를 재현
- **학습 시각화**: 3시드 학습곡선·비교표를 그래프로 출력
- **LazyEnemy 평가**: 학습에 없던 상대(HackAtari LazyEnemy)에서 A·B 점수 측정, B가 떨어지는 원인 분석
- **고치기 시도**: 학습 상대를 섞은 에이전트 C·D·D2 학습과 판정, 모델 고르는 방식 비교 → [결과 문서](project2/EXTENSION_RESULTS.md)
- **추가 확장**: 습관 유무에 따른 행동 비교로 '끝 치기' 발견 → 끝 치기 공 막기(개입) → 끝 치기를 겨냥한 학습 상대로 에이전트 E 학습 → [결과 문서 10절](project2/EXTENSION_RESULTS.md)

---

## 기술 스택

| 항목 | 내용 |
|---|---|
| Language | Python 3.8 |
| 강화학습 | Stable-Baselines3 2.0.0 (PPO, MLP 2×64) |
| 객체 탐지 | OCAtari |
| 환경 | gymnasium 0.28.1, ale-py 0.10.1 (ALE/Pong-v5) |
| 트리 증류 | VIPER (scikit-learn DecisionTree) |
| 분석·시각화 | SciPy(상관), matplotlib(차트) |
| 실행 환경 | WSL2 (Ubuntu) |
| 기반 코드 | k4ntz/SCoBots (MIT License) — 포크 후 수정 |

---

## 프로젝트 구조

```
scobots/                       # k4ntz/SCoBots 포크 (MIT License)
├── README.md                  # 이 문서
├── README_SCoBots.md          # 원본 SCoBots README
├── scobi/  utils/             # 원본 SCoBots 코드
│   ├── scobi/core.py          # 화면 객체 → 개념 변환 환경 [수정: 환경변수로 적 객체를 입력에서 제외]
│   ├── utils/viper.py         # VIPER 결정트리 추출 알고리즘 [수정: GPU가 없으면 CPU로 실행]
│   └── viper_extract.py       # 학습된 에이전트에서 결정트리 뽑기 [수정: CPU 실행, C·D 폴더 이름 인식]
├── eval.py  train.py  ...     # 원본 (평가·학습)
├── resources/checkpoints/     # 학습된 에이전트 (A / B / C / D / E, seed 0·16·32)
├── resources/viper_extracts/  # C·D VIPER 트리 (best 4개)
└── project2/                  # 본 프로젝트 구현 코드
    ├── EXTENSION_RESULTS.md   # 확장 결과 문서
    ├── train_long.py          # 학습 스크립트 (train.py + 옵션 추가)
    ├── correlation.py         # 적↔공 상관계수 (base / LazyEnemy)
    ├── plot_curves.py         # 학습곡선 (A·B, A·B·C·D)
    ├── viper_interpret.py     # 결정트리 분기 피처 분석 (A·B, C·D)
    ├── hackatari_eval*.py     # LazyEnemy 평가
    ├── hackatari_diag_ckpt*.py  # 확장 진단 평가와 판정
    ├── train_c.py  train_d.py  train_d2.py  run_*.sh  # 확장 에이전트 학습·평가
    ├── hackatari_block.py  run_block.sh              # 추가 확장: 받아친 위치 기록, 끝 치기 공 막기
    ├── habit_analysis.py  plot_habit.py              # 추가 확장: 분석 표, 보고서 그림
    ├── train_e.py  run_e.sh  e12_judge.py            # 추가 확장: 에이전트 E 학습·평가·판정
    ├── select_ckpt.py  select_habit.py               # 모델 고르는 방식 비교
    ├── record_gif.py          # 실제 플레이 GIF 녹화
    └── results/               # 결과물 (분석 종류별)
        ├── curves/            # 학습곡선 그림·출력
        ├── correlation/       # 상관계수 그림·출력
        ├── viper/             # VIPER 분석 출력 (A·B, C·D)
        ├── hackatari/         # LazyEnemy 평가, 확장 원자료(diag_ckpt/), 추가 확장(habit/: 원자료·요약·그림)
        └── videos/            # 플레이 영상 GIF
```


---

## 실행 방법

### 1. 환경

| 항목 | 내용 |
|---|---|
| OS | Windows + WSL2 (Ubuntu) — 다른 Linux도 가능 |
| Python | 3.8 (conda) |
| 주요 패키지 | gymnasium 0.28.1 · stable-baselines3 2.0.0 · ocatari 2.0.0 · torch (CPU) |
| ale-py | 0.10.1 (실험에 쓴 버전, 아래 설치 명령으로 맞춤) |
| GPU | 필요 없음 (CPU만 사용) |

```bash
# 저장소 클론
git clone https://github.com/Huirae2421/SCoBots.git
cd SCoBots

# 환경 구성
conda create -n scobots python=3.8 -y
conda activate scobots
pip install -r requirements.txt "stable-baselines3[extras]==2.0.0"
pip install "ale-py==0.10.1"   # 실험에 쓴 버전으로 맞춤

# HackAtari (NoEnemy · LazyEnemy 평가용). pip 릴리스에는 hidden_enemy가 없어 커밋을 고정해 설치
pip install --no-deps "git+https://github.com/k4ntz/HackAtari.git@8ca2bdf1cd3a9ef34834d9c77943380bcf3a7945"
```

- stable-baselines3는 autorom 버전 문제로 `requirements.txt`에 없어서 위처럼 함께 설치합니다.

### 2. 데이터

따로 받을 데이터셋은 없습니다. 게임 화면은 실행할 때 ALE(Atari Pong)가 직접 만들고, OCAtari가 그 화면에서 공 · 내 패들 · 적의 위치를 뽑아 학습에 씁니다.

학습된 모델도 저장소에 들어 있어서, 학습 없이 바로 평가와 분석을 재현할 수 있습니다.

| 폴더 | 내용 |
|---|---|
| `resources/checkpoints/` | A · B · C · D · E 에이전트, 시드 0 · 16 · 32 (폴더마다 `best_model.zip` + `best_vecnormalize.pkl`) |
| `resources/viper_extracts/` | C · D 에이전트에서 뽑은 결정트리 |
| `project2/results/` | 이미 실행해 둔 분석 결과 (그림 · 표 · 원자료) |

### 3. 명령어

모든 명령은 **저장소 루트**에서 실행합니다. `project2/` 스크립트는 import 때문에 `PYTHONPATH=.`를 붙입니다.
**적을 지운 에이전트(B · C · D · D2 · E)를 다룰 때는 앞에 `SCOBI_EXCLUDE_OBJECTS=Enemy`를 붙입니다.** 없으면 입력 피처 수가 달라져 모델을 불러올 수 없습니다.

```bash
# (1) 재현: 원래 게임 점수 (논문 Table 1 비교, 20판, 평가 시드 84)
python eval.py -g Pong -s 0 -r env -t 20                                           # A (적 포함)
SCOBI_EXCLUDE_OBJECTS=Enemy python eval.py -g Pong -s 0 -r env -p external -t 20   # B (적 제거)

# (2) 재현: 적을 숨기거나 멈추게 한 환경 (A·B × 3시드 × base/NoEnemy/LazyEnemy)
PYTHONPATH=. python project2/hackatari_eval.py --episodes 20

# (3) 재현: 분석
PYTHONPATH=. python project2/correlation.py       # 적 ↔ 공 높이 상관계수
PYTHONPATH=. python project2/plot_curves.py       # 학습곡선
PYTHONPATH=. python project2/viper_interpret.py   # 결정트리 해석

# (4) 확장: LazyEnemy 진단 (에이전트·시드·조건별 점수와 득점용 공 통계)
PYTHONPATH=. python project2/hackatari_diag_ckpt.py --agent B --seed 16 --ckpts best \
    --conds base Lazy LazyNoBallX LazyOld Perturb --episodes 20 --tag e2

# (5) 추가 확장: 끝 치기 분석 · 막기 시험 (학습 없음, 원자료는 커밋되어 있어 표·그림만 다시 만들 수도 있음)
bash project2/run_block.sh                        # 받아친 위치 기록 + 끝 치기 공 막기 (best 12개)
python project2/habit_analysis.py                 # 표 → project2/results/hackatari/habit/habit_summary.md
python project2/plot_habit.py                     # 보고서 그림 → project2/results/hackatari/habit/figs/
PYTHONPATH=. python project2/hackatari_diag_ckpt.py --agent E --seed 0 --ckpts best --conds base Lazy --episodes 20 --tag e12

# (6) 학습 (선택, 시드당 CPU로 약 2.5~3시간)
PYTHONPATH=. python project2/train_long.py -g Pong -s 0 -env 8 -r env                                   # A
SCOBI_EXCLUDE_OBJECTS=Enemy PYTHONPATH=. python project2/train_long.py -g Pong -s 0 -env 8 -r env -p external   # B
SCOBI_EXCLUDE_OBJECTS=Enemy PYTHONPATH=. python project2/train_c.py -g Pong -s 0 -env 8 -r env -p external      # C
bash project2/run_d.sh 0 16          # D 학습 + 평가 (D2는 run_d2.sh)
bash project2/run_e.sh               # E 학습 + 평가 + 판정 (시드 0 → 16 → 32)
```

- `run_*.sh`는 팀 PC 경로(`~/miniforge3/envs/scobots`, 로그 폴더)를 쓰므로, 다른 PC에서는 스크립트 위쪽의 `PY`와 `LOGDIR` 값을 바꿔서 실행합니다.
- 분석 스크립트를 다시 실행하면 그림은 `project2/` 바로 아래에 생기고, 결과는 화면에 출력됩니다. 커밋된 결과물은 `project2/results/`에 분석 종류별로 정리해 두었습니다.

---

## 수행 내역

### 직접 구동 (재현)

공개 사전학습 모델을 받을 수 없어 **모든 에이전트를 처음부터 학습**했습니다 (PPO, 2,000만 스텝, 시드 0·16·32, CPU).

| 항목 | 논문 | 재현 결과 |
|---|---|---|
| 원래 게임 점수 A / B | 17.2 ± 1.9 / 17.5 ± 1.8 | **17.70 ± 2.25 / 18.52 ± 1.27** |
| 적 ↔ 공 높이 상관 (Pearson / Spearman / Kendall) | 0.996 / 0.995 / 0.964 | **0.994 / 0.995 / 0.962** |
| 적을 숨기면 (NoEnemy) A / B | A 붕괴, B 유지 | **A −21.00 / B 18.85** |
| 결정트리 (VIPER) | A가 적 위치로 분기 | A는 적 피처 16개 사용, B는 0개 |

### 직접 수정한 부분 (원본 코드)

원본 SCoBots 파일은 아래 3곳만 고쳤습니다.

| 파일 | 수정 내용 | 이유 |
|---|---|---|
| `scobi/core.py` | 환경변수 `SCOBI_EXCLUDE_OBJECTS`로 특정 객체(적)를 입력에서 제외 | 적을 지운 에이전트 B 학습·평가 |
| `utils/viper.py` | CUDA가 없으면 CPU로 실행 | GPU 없는 환경 |
| `viper_extract.py` | `device=cpu`, C·D 폴더 이름 인식 | CPU 실행, 확장 에이전트 트리 추출 |

NoEnemy · LazyEnemy 평가는 원본 파일을 고치지 않고, `project2/` 스크립트가 실행할 때만 환경 생성 함수(`scobi.environments.ocgym.make`)를 HackAtari로 바꿔 끼우는 방식으로 했습니다.

### 새로 만든 코드 (`project2/`)

| 구분 | 파일 | 하는 일 |
|---|---|---|
| 재현 · 학습 | `train_long.py` | 원본 `train.py`에 학습 길이·평가 주기·체크포인트 저장 옵션 추가 |
| 재현 · 분석 | `correlation.py` | 적 ↔ 공 높이 상관계수 (원래 게임 / LazyEnemy) |
| | `plot_curves.py` | 학습곡선 (A·B, A·B·C·D) |
| | `viper_interpret.py` | 결정트리가 무엇을 보고 판단하는지 (피처 중요도, 판단 경로) |
| | `hackatari_eval.py` | 원래 게임 · NoEnemy · LazyEnemy 평가 (논문 Fig. 3 방식) |
| | `hackatari_eval_oldlazy.py` | 논문 당시 버전 LazyEnemy(@688e27c)로 다시 평가 |
| 확장 · 진단 | `hackatari_diag_ckpt.py`, `..._analyze.py` | 저장 모델별·상대별 평가, 득점용 공 통계, 적 위치 개입 실험 |
| 확장 · 고치기 | `train_c.py`, `train_d.py`, `train_d2.py` | 판마다 학습 상대를 바꾸는 환경 (흔들림 · 늦게 따라감 · 무작위로 멈추는 적(새로 만듦)) |
| | `select_ckpt.py`, `select_habit.py` | 모델 고르는 방식 비교 (습관 진단으로 고르기 포함) |
| 추가 확장 | `hackatari_block.py`, `run_block.sh` | 받아친 위치(오프셋)를 공마다 기록, 끝 치기 공 막기와 무작위 막기 대조군 |
| | `habit_analysis.py`, `plot_habit.py` | 습관 유무별 행동 지표 비교, 막기 판정, 학습 중 끝 치기 비율, 보고서 그림 |
| | `train_e.py`, `run_e.sh`, `e12_judge.py` | 끝 치기 공을 확률 0.7로 받아내는 상대로 E 학습, 평가와 판정 |
| 시각 자료 | `record_gif.py` | 학습된 에이전트의 실제 플레이를 GIF로 녹화 |
| 실행 묶음 | `run_*.sh` | 학습 → 평가 → 판정을 한 번에 실행 |

### 직접 확장한 부분

1. **LazyEnemy에서 교정된 B의 붕괴 발견** — 적이 실제로 멈추는 최신 HackAtari에서 B가 3시드 평균 **8.32점**으로 떨어짐 (시드 16·32만 붕괴). 논문 당시 버전에서는 17.42점으로 논문과 같음.
2. **원인 분석**
   - 가설 1 (적이 공 높이에 없어서): 공을 받아친 순간 적을 옮기는 개입 실험 → 아무 곳에 옮겨도 회복 → **철회**
   - 원인: 원래 게임의 적만 못 받는 **'득점용 공'(적이 20\~35 움직여야 받는 공)** 에 무너지는 시드는 24\~29% 의존, 정상 시드는 3\~5%
   - 12개 에이전트(B·C·D·D2 × 3시드) 모두에서 이 습관이 있으면 무너지고(점수 하락 8.05\~16.95), 없으면 버팀(0.15\~3.45)
3. **고치기 시도** — 학습 상대를 섞은 에이전트 C · D · D2를 학습. Lazy 평균 **8.32 → C 12.72 · D 14.17**로 올랐지만 미리 정한 기준에는 미달, 습관은 시드에 따라 남음.
4. **모델 고르는 방식 비교** — 습관이 학습 2\~4M 스텝에 생겨 끝까지 남아, 고르는 방식만으로는 해결되지 않음.
5. **습관의 정체 찾기 (추가 확장)** — 습관 유무로 나눈 12개 에이전트의 행동 지표 8개를 비교하니 **받아친 위치만 두 무리를 나눔**. 습관 있는 7개는 공의 36\~56%를 패들 아래쪽 끝으로 받아침('끝 치기'), 없는 5개는 3\~9%. 끝 치기는 습관이 생기는 2\~4M에 함께 생기고, base 적은 끝 치기 공을 10\~12%만 받아냄(나머지 공 75\~84%).
6. **끝 치기 공 막기 (개입 실험)** — 끝 치기 공을 적이 반드시 받게 하자 습관 7개는 14.70\~23.45점 하락, 7개 중 6개가 같은 수를 무작위로 막을 때보다 3점 이상 더 떨어짐. 습관 없는 5개는 1.10\~1.55점 하락.
7. **에이전트 E** — 끝 치기 공을 확률 0.7로 받아내는 상대로 학습(나머지 공과 비슷하게만 받도록). **세 시드 모두 습관이 생기지 않았고 LazyEnemy 평균 17.23점**(B 8.32 · C 12.72 · D 14.17 · D2 10.40). 대신 base 평균 17.72점으로 습관 모델(19.01점)보다 약 1.3점 낮음.

### 실험을 믿을 수 있게 한 장치

- **성공 기준과 판정 규칙을 결과를 보기 전에 정함** (C · D · D2 판정, 개입 실험 판정)
- **대조군**: 적을 공 높이로 옮기는 조건과 무작위로 옮기는 조건을 함께 비교
- **평가 시드를 바꿔 재확인**: C의 개선은 평가 시드 84 · 85 · 86 모두에서 확인
- **미리 예측 후 검증**: D 시드 32의 붕괴를 득점용 공 지표로 결과 전에 예측하고 맞힘
- **추가 확장도 같은 방식**: 막기 시험 판정 기준과 E의 성공 기준을 실행 전에 기록. 막기 시험에는 같은 수의 공을 무작위로 막는 대조군을 두고, 습관 없는 모델에 50%를 막는 조건으로 대조군 자체도 다시 확인

### 실제 플레이 영상

화면 위 숫자는 점수(왼쪽 적, 오른쪽 나)입니다. `project2/record_gif.py`로 녹화했습니다.

| 적을 숨기면: A (적을 보던 에이전트) | 적을 숨기면: B (적을 지운 에이전트) |
|:---:|:---:|
| <img src="project2/results/videos/pong_noenemy_A0.gif" width="200"> | <img src="project2/results/videos/pong_noenemy_B0.gif" width="200"> |
| 공을 거의 못 받음 (16초 동안 0 : 7) | 평소처럼 받아침 (1 : 1) |

| LazyEnemy: B 시드16 (습관 있음) | LazyEnemy: C 시드16 (습관 있음) | LazyEnemy: D 시드16 (습관 없음) |
|:---:|:---:|:---:|
| <img src="project2/results/videos/pong_lazy_B16.gif" width="200"> | <img src="project2/results/videos/pong_lazy_C16.gif" width="200"> | <img src="project2/results/videos/pong_lazy_D16.gif" width="200"> |
| 20판 평균 2.40점 | 20판 평균 9.15점 | 20판 평균 16.55점 |

자세한 수치와 판정은 [`project2/EXTENSION_RESULTS.md`](project2/EXTENSION_RESULTS.md)에 있습니다.

---

## 팀 구성

| 역할 | 이름 | 학번 | 담당 |
|---|---|---|---|
| 팀장 | 김희래 | 20211873 | A·B 에이전트 재현 학습, LazyEnemy 평가·개입 실험, 확장(C·D·D2 학습과 원인 분석), 추가 확장(끝 치기 분석·막기 시험·E 학습) |
| 팀원 | 이호민 | 20222040 | VIPER 결정트리 분석 (`viper_interpret.py`, A·B 비교와 C·D 비교) |
| 팀원 | 전도현 | 20231993 | 적-공 상관계수·학습곡선 분석 (`correlation.py`, `plot_curves.py`, A·B와 C·D) |
