"""
train_e.py — 확장 E12: 에이전트 E 학습 (B + '끝으로 친 공을 확률 0.7로 받아내는 상대')

E = B와 같은 설정(pruned 18차원, 적 입력 제외, 20M, env 8). 학습 상대만 바꿈:
  - base 적 AI 그대로 두되, 내가 오프셋(공y - 내 패들y, 받아치기 직전 스텝) 14 이상으로 받아친 공은
    확률 EDGE_P로 '막기 대상'이 됨 → 공이 적 쪽 구역(공 x <= ZONE)에 들어온 뒤 적 패들을 공 높이로 맞춤.
  - EDGE_P = 0.7: 끝으로 친 공의 적 받기 비율을 약 0.11 → 약 0.73으로 올려 나머지 공(0.75~0.84)과 비슷하게.
  - 평가 환경(best_model 선택)은 B와 같이 base 그대로.
  - 설계 근거·성공 기준: EXTENSION_RESULTS.md 10.3절 (학습 전 고정). B~D2 결과와 습관 분석을 본 뒤 설계했음.

실행 (저장소 루트):
  SCOBI_EXCLUDE_OBJECTS=Enemy PYTHONPATH=. python project2/train_e.py -g Pong -s 0 -env 8 -r env -p external
확인만 (학습 없음):
  SCOBI_EXCLUDE_OBJECTS=Enemy PYTHONPATH=. python project2/train_e.py -g Pong -s 0 -env 8 -r env -p external --check
"""
import os
import sys
import importlib.util
from collections import Counter

import numpy as np

EXP_SUFFIX = "_E-edge"
EDGE_P = 0.7               # 끝 치기 공을 막을 확률
EDGE_OFF = 14              # 끝 치기 기준 오프셋
ZONE = 49 + 50             # 적 쪽 구역 (공 x <= ZONE)
REPORT_EVERY = 200         # 환경마다 이 판 수마다 막기 통계 출력

CHECK = "--check" in sys.argv
if CHECK:
    sys.argv.remove("--check")


def _seed_arg():
    for i, a in enumerate(sys.argv):
        if a in ("-s", "--seed"):
            return int(sys.argv[i + 1])
    raise SystemExit("-s 시드를 지정하세요")


TRAIN_SEED = _seed_arg()
EVAL_SEED_START = (TRAIN_SEED + 42) * 2   # train_long.py의 eval_env_seed 규칙과 같음

if os.environ.get("SCOBI_EXCLUDE_OBJECTS") != "Enemy":
    raise SystemExit("E는 B와 같이 SCOBI_EXCLUDE_OBJECTS=Enemy 가 필요합니다")

import scobi.core as scobi_core  # noqa: E402

_CUR_SEED = [None]
_orig_env_init = scobi_core.Environment.__init__


def _env_init(self, env_name, seed=None, *args, **kwargs):
    _CUR_SEED[0] = seed
    _orig_env_init(self, env_name, seed, *args, **kwargs)


scobi_core.Environment.__init__ = _env_init

import scobi.environments.ocgym as ocgym  # noqa: E402
from hackatari.core import HackAtari  # noqa: E402


class EdgeBlocker:
    """끝으로 친 공을 확률 EDGE_P로 적이 받아내게 함.
    판정(tick)은 post_detection(스텝당 1회, 진단 기록과 같은 RAM 시점), 적 맞추기(hold)는 step(프레임마다).
    RAM: 공 x=49, 공 y=54, 적 y=50, 적 제어=21, 내 패들 y=51. 공 x 증가 = 내 쪽."""

    def __init__(self, env, seed):
        self.env = env
        self.rng = np.random.RandomState(20_000 + (seed or 0))
        self.counts = Counter()
        self._clear()
        self.episodes = 0

    def _clear(self):
        self.prev = None
        self.dir = 0
        self.armed = False      # 이번 공이 막기 대상인지 (받아친 순간 결정)
        self.on = False         # 적 맞추기 중

    def on_reset(self):
        self._clear()
        self.episodes += 1
        if self.episodes % REPORT_EVERY == 0:
            c = self.counts
            print("[E-edge] env_seed=%s episodes=%d hits=%d edge=%d armed=%d (edge비율 %.2f, 막기비율 %.2f)" % (
                _CUR_SEED[0], self.episodes, c["hit"], c["edge"], c["armed"],
                c["edge"] / max(1, c["hit"]), c["armed"] / max(1, c["edge"])), flush=True)

    def hold(self):
        if self.on:
            by = int(self.env.get_ram()[54])
            if by != 0:
                self.env.set_ram(21, int(min(max(by, 44), 206)))

    def tick(self):
        ram = self.env.get_ram().copy()
        prev, self.prev = self.prev, ram
        if prev is None:
            return
        inplay = ram[54] != 0 and ram[49] > 49 and prev[54] != 0 and prev[49] > 49
        dx = int(ram[49]) - int(prev[49])
        if not (inplay and 0 < abs(dx) < 20):
            if not inplay:
                self.dir, self.armed, self.on = 0, False, False
            return
        d = 1 if dx > 0 else -1
        if self.dir == 1 and d == -1:                    # 내가 받아침
            off = int(prev[54]) - int(prev[51])
            self.counts["hit"] += 1
            edge = off >= EDGE_OFF
            self.counts["edge"] += edge
            self.armed = bool(edge and self.rng.rand() < EDGE_P)
            self.counts["armed"] += self.armed
        if d == 1:                                       # 내 쪽으로 오는 중
            self.armed, self.on = False, False
        if d == -1 and self.armed and int(ram[49]) <= ZONE:
            self.on = True
        self.dir = d


BLOCKERS = []


def _patched_make(env_name, *args, notify=False, **kwargs):
    env = HackAtari(env_name, modifs=[], mode="ram", **kwargs)
    seed = _CUR_SEED[0]
    if seed is not None and seed >= EVAL_SEED_START:
        return env                      # 평가 환경: base 그대로 (B와 같은 모델 선택 기준)
    b = EdgeBlocker(env, seed)
    env.reset_modifs.append(b.on_reset)
    env.step_modifs.append(b.hold)
    env.post_detection_modifs.append(b.tick)
    BLOCKERS.append(b)
    return env


ocgym.make = _patched_make

import utils.parser.parser as P  # noqa: E402

_orig_parse = P.parse_train


def _parse_train():
    d = _orig_parse()
    d["exp_name"] = d["exp_name"] + EXP_SUFFIX
    return d


P.parse_train = _parse_train


def check():
    """학습 없이 점검: 폴더 이름, 관측 차원, 끝 치기 공 막기가 도는지, 평가 환경이 base인지.
    무작위 행동이라 끝 치기가 드물 수 있음 → 통계는 동작 여부만 봄."""
    from scobi import Environment
    d = P.parse_train()
    print("실험 이름:", d["exp_name"])
    print("체크포인트 폴더:", "resources/checkpoints/" + d["exp_name"],
          "(이미 있음!)" if os.path.exists("resources/checkpoints/" + d["exp_name"]) else "(새로 생성됨)")
    print("focus:", d["focus_dir"], d["pruned_ff_name"])
    rng = np.random.RandomState(0)
    for rank in range(2):
        env = Environment(d["env"], seed=TRAIN_SEED + rank, focus_dir=d["focus_dir"],
                          focus_file=d["pruned_ff_name"], silent=True, refresh_yaml=False)
        if rank == 0:
            print("관측 차원:", env.observation_space.shape, "(B와 같으려면 18)")
        b = BLOCKERS[-1]
        for ep in range(3):
            env.reset(seed=TRAIN_SEED + rank + 1000 * ep)
            for _ in range(3000):
                _, _, term, trunc, _ = env.step(rng.randint(env.action_space.n))
                if term or trunc:
                    break
        print("  train env seed=%d 통계 %s" % (TRAIN_SEED + rank, dict(b.counts)))
        env.close()
    n_before = len(BLOCKERS)
    ev = Environment(d["env"], seed=EVAL_SEED_START, focus_dir=d["focus_dir"],
                     focus_file=d["pruned_ff_name"], silent=True, refresh_yaml=False)
    print("평가 환경(seed=%d) 막기 적용 여부:" % EVAL_SEED_START,
          "적용됨 (문제!)" if len(BLOCKERS) > n_before else "적용 안 됨 = base (정상)")
    ev.close()


if __name__ == "__main__":
    if CHECK:
        check()
    else:
        spec = importlib.util.spec_from_file_location("train_long", "project2/train_long.py")
        tl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tl)
        tl.main()
