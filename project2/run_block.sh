#!/usr/bin/env bash
# 추가 확장 실험(E12) 평가 묶음: 받아친 위치 기록 + 끝 치기 공 막기 시험 (학습 없음, best 모델만)
#   판정 기준은 실행 전에 고정 (EXTENSION_RESULTS.md 11절)
#   1) pair    : B 3시드 base 10판 (받아친 위치와 적 결과를 공마다 짝지어 기록)
#   2) block   : best 12개 × (base, BlockEdge, BlockRand) × 20판. BlockRand 확률 = 그 모델의 끝 치기 비율
#   3) block50 : 습관 없는 5개에 무작위 50% 막기 (대조 확인)
# 실행 (저장소 루트):  bash project2/run_block.sh    → project2/results/hackatari/habit/
# 다른 PC에서는 PY 값을 바꿔서 실행. 모델 12개를 동시에 돌리므로 코어가 적으면 시간이 더 걸림.
set -u
cd "$(dirname "$0")/.."
PY=~/miniforge3/envs/scobots/bin/python
RUN="PYTHONPATH=.:project2 $PY -u -W ignore project2/hackatari_block.py"
mkdir -p project2/results/hackatari/habit/logs
L=project2/results/hackatari/habit/logs

for s in 0 16 32; do
  eval "$RUN --agent B --seed $s --ckpts best --conds base --episodes 10 --tag pair" > $L/pair_B_$s.log 2>&1 &
done
wait

# 모델별 끝 치기 비율 (best, base, 평가 시드 84, 10판; habit_analysis.py 2절과 같은 값)
while read AG S P; do
  ( export BLOCK_P=$P; eval "$RUN --agent $AG --seed $S --ckpts best --conds base BlockEdge BlockRand --episodes 20 --tag block" > $L/block_${AG}_$S.log 2>&1 ) &
done <<'TABLE'
B 0 0.091
B 16 0.517
B 32 0.56
C 0 0.038
C 16 0.515
C 32 0.468
D 0 0.032
D 16 0.053
D 32 0.507
D2 0 0.549
D2 16 0.359
D2 32 0.036
TABLE
wait

for AS in "B 0" "C 0" "D 0" "D 16" "D2 32"; do
  set -- $AS
  ( export BLOCK_P=0.5; eval "$RUN --agent $1 --seed $2 --ckpts best --conds BlockRand --episodes 20 --tag block50" > $L/block50_$1_$2.log 2>&1 ) &
done
wait
$PY project2/habit_analysis.py > /dev/null && echo "요약: project2/results/hackatari/habit/habit_summary.md"
