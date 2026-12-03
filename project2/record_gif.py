"""
record_gif.py — 학습된 에이전트의 실제 플레이를 GIF로 녹화 (발표·README용)

[코드 설명]
hackatari_eval.py와 같은 방식(scobi의 환경 생성을 HackAtari로 교체)으로 환경을 만들고,
best_model로 결정적 행동을 하며 매 스텝 화면(ALE RGB)을 모아 GIF로 저장한다.
화면 위 숫자는 게임 점수(왼쪽 적, 오른쪽 나)이다. NoEnemy는 적을 '에이전트 입력에서만' 지우므로 화면에는 적이 보인다.

실행 (저장소 루트):
  PYTHONPATH=. python project2/record_gif.py --agent A --seed 0 --cond NoEnemy
  PYTHONPATH=. python project2/record_gif.py --agent B --seed 16 --cond Lazy --skip 1500
  (B·C·D는 SCOBI_EXCLUDE_OBJECTS=Enemy 를 스크립트가 알아서 설정한다)
출력: project2/results/videos/pong_<조건>_<에이전트><시드>.gif (320×420, 약 15fps)
"""
import argparse
import os

from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv

import scobi.environments.ocgym as ocgym
from hackatari.core import HackAtari

_MODIFS = []


def _patched_make(env_name, *args, notify=False, **kwargs):
    return HackAtari(env_name, modifs=_MODIFS, mode="ram", **kwargs)


ocgym.make = _patched_make
from scobi import Environment  # noqa: E402  (패치 후 import)

AGENTS = {
    "A": ("Pong_seed{s}_reward-env_oc", "default_focus_Pong-v5.yaml", False),
    "B": ("Pong_seed{s}_reward-env_oc_pruned-external", "pruned_pong.yaml", True),
    "C": ("Pong_seed{s}_reward-env_oc_pruned-external_C-mix", "pruned_pong.yaml", True),
    "D": ("Pong_seed{s}_reward-env_oc_pruned-external_D-freeze", "pruned_pong.yaml", True),
    "D2": ("Pong_seed{s}_reward-env_oc_pruned-external_D2-freeze", "pruned_pong.yaml", True),
}
CONDS = {"base": [], "NoEnemy": ["hidden_enemy"], "Lazy": ["lazy_enemy"]}
EVAL_SEED = 84


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", choices=list(AGENTS), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cond", choices=list(CONDS), default="base")
    ap.add_argument("--skip", type=int, default=60, help="녹화 전에 건너뛸 스텝 수 (15스텝 ≈ 1초)")
    ap.add_argument("--steps", type=int, default=240, help="녹화할 스텝 수")
    ap.add_argument("--out", default="project2/results/videos")
    args = ap.parse_args()

    global _MODIFS
    _MODIFS = CONDS[args.cond]
    ckpt, focus, exclude = AGENTS[args.agent]
    if exclude:
        os.environ["SCOBI_EXCLUDE_OBJECTS"] = "Enemy"
    else:
        os.environ.pop("SCOBI_EXCLUDE_OBJECTS", None)
    base = "resources/checkpoints/" + ckpt.format(s=args.seed)
    env = Environment("ALE/Pong-v5", focus_dir=base, focus_file=focus,
                      draw_features=False, reward=0, silent=True, refresh_yaml=False)
    env.reset(seed=EVAL_SEED)
    venv = DummyVecEnv([lambda: env])
    venv = VecNormalize.load(base + "/best_vecnormalize.pkl", venv)
    venv.training = False
    venv.norm_reward = False
    model = PPO.load(base + "/best_model")

    obs = venv.reset()
    frames, score = [], 0.0
    for t in range(args.skip + args.steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, done, _ = venv.step(action)
        score += float(r[0])
        if t >= args.skip:
            frames.append(Image.fromarray(env.ale.getScreenRGB()).resize((320, 420), Image.NEAREST))
        if done[0]:
            break
    venv.close()

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "pong_%s_%s%d.gif" % (args.cond.lower(), args.agent, args.seed))
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=32) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=66, loop=0, optimize=True)
    print("%s  %d frames, 누적 점수 %+.0f, %d KB" % (path, len(frames), score, os.path.getsize(path) // 1024))


if __name__ == "__main__":
    main()
