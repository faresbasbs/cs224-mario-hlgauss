"""Record one game per checkpoint as an MP4, to watch the methods side by side (and for the slides).

Same game as verify.py: starts at 1-1 with 3 lives, greedy policy, until game over or 8-4. The game is
deterministic, so the video shows exactly what verify.py scores. One emulator step is 4 frames, so 15 steps/s
plays at real NES speed.

    python record_games.py runs/hl_gauss_seed0/final.pt runs/two_hot_seed0/final.pt --out videos
    python record_games.py "runs/*_seed*/final.pt" pretrained.pt --out videos

Writes videos/<run>_seed<N>.mp4 and videos/games.json (stages cleared, score, furthest stage, steps).
Needs imageio and imageio-ffmpeg.
"""
import argparse
import glob
import json
import re
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

import agent as agent_lib
from mario_env import StageTracker, make_env, seed_everything

MAX_STEPS = 20_000


def video_name(path: Path) -> str:
    return path.parent.name if re.fullmatch(r".+_seed\d+", path.parent.name) else path.stem


def record(path: Path, out_dir: Path, fps: int) -> dict:
    policy = agent_lib.load_policy(path)
    env = make_env(actions=policy.actions, shaped=False, render_mode="rgb_array")
    name = video_name(path)
    try:
        obs, info = env.reset()
        policy.reset()
        tracker, steps, done = StageTracker(info), 0, False
        with imageio.get_writer(out_dir / f"{name}.mp4", fps=fps, codec="libx264", quality=7,
                                macro_block_size=16, ffmpeg_params=["-vf", "scale=512:480:flags=neighbor"]) as w:
            w.append_data(env.render())
            while not done and not tracker.finished and steps < MAX_STEPS:
                with torch.no_grad():
                    action = int(policy.act(np.asarray(obs)))
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                tracker.update(info)
                w.append_data(env.render())
                steps += 1
        return {"name": name, "checkpoint": path.as_posix(), "stages_cleared": tracker.cleared,
                "last_stage": tracker.stage_name(), "score": int(info["score"]), "steps": steps,
                "seconds": round(steps / fps, 1)}
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+", help="checkpoint paths or globs")
    p.add_argument("--out", default="videos")
    p.add_argument("--fps", type=int, default=15)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(0)
    games = []
    for path in sorted({Path(f) for c in args.checkpoints for f in (glob.glob(c) or [c])}):
        g = record(path, out, args.fps)
        print(f"{g['name']}: cleared {g['stages_cleared']}, reached {g['last_stage']}, score {g['score']}, "
              f"{g['steps']} steps", flush=True)
        games.append(g)
    old = json.loads((out / "games.json").read_text()) if (out / "games.json").exists() else []
    merged = {g["name"]: g for g in old + games}
    (out / "games.json").write_text(json.dumps(list(merged.values()), indent=1))


if __name__ == "__main__":
    main()
