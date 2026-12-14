#!/usr/bin/env bash
# 에이전트 E 학습 + 평가 (설계·성공 기준: EXTENSION_RESULTS.md 10.3절, 2026-12-13 학습 전 고정)
#   seed 0 → 16 → 32 차례로 학습 (시드당 약 2.5시간 예상) → 시드마다 끝나면 바로 평가
#   평가: best 모델 base·Lazy 20판(e12), 체크포인트 1~20M base 10판(e12c), 평가 시드 84
# 주의: 실행 중 Claude 앱을 닫으면 WSL이 꺼져 학습이 죽음 (최소화는 괜찮음). PC 절전도 꺼 둘 것.
# 실행 (저장소 루트):  bash project2/run_e.sh            # seed 0 16 32
set -u
cd "$(dirname "$0")/.."
PY=~/miniforge3/envs/scobots/bin/python
LOGDIR=/mnt/d/my_Assignment/IoT_Project2/logs
if [ $# -gt 0 ]; then SEEDS=("$@"); else SEEDS=(0 16 32); fi
SUM="$LOGDIR/train_E.log"
echo "########## E 학습 시작: $(date "+%F %T")  seeds=${SEEDS[*]} ##########" | tee -a "$SUM"
for s in "${SEEDS[@]}"; do
  dir="resources/checkpoints/Pong_seed${s}_reward-env_oc_pruned-external_E-edge"
  if [ -e "$dir/best_model.zip" ] && [ -e "$dir/training_checkpoints/model_20000000_steps.zip" ]; then
    echo ">>> seed$s 학습 건너뜀: 이미 끝남" | tee -a "$SUM"
  else
    echo ">>> E seed$s 학습 시작: $(date "+%F %T")" | tee -a "$SUM"
    SCOBI_EXCLUDE_OBJECTS=Enemy PYTHONPATH=. "$PY" -u -W ignore project2/train_e.py \
        -g Pong -s "$s" -env 8 -r env -p external > "$LOGDIR/train_E_seed${s}.log" 2>&1
    echo ">>> E seed$s 학습 종료: $(date "+%F %T")  exit=$?" | tee -a "$SUM"
  fi
  # 평가 (다음 시드 학습과 겹치지 않게 차례로)
  PYTHONPATH=. "$PY" -u -W ignore project2/hackatari_diag_ckpt.py --agent E --seed "$s" --ckpts best \
      --conds base Lazy --episodes 20 --tag e12 > "$LOGDIR/diag_e12_E_seed${s}.log" 2>&1
  PYTHONPATH=. "$PY" -u -W ignore project2/hackatari_diag_ckpt.py --agent E --seed "$s" \
      --ckpts 1 2 3 4 5 6 8 10 15 20 --conds base --episodes 10 --tag e12c > "$LOGDIR/diag_e12c_E_seed${s}.log" 2>&1
  echo ">>> E seed$s 평가 종료: $(date "+%F %T")" | tee -a "$SUM"
  grep -h "ck=" "$LOGDIR/diag_e12_E_seed${s}.log" | tee -a "$SUM"
done
"$PY" project2/e12_judge.py | tee -a "$SUM"
echo "E_DONE: $(date "+%F %T")" | tee -a "$SUM"
