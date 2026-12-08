"""Demo: watch a trained agent solve mazes it has never seen, saved as a GIF and an MP4 movie.

No training is needed; the trained models are included in runs/<name>/model.zip.

  python demo.py                                  # best included model, 4 held-out mazes
  python demo.py --model visit_loop_s0 --size 15  # 9x9-trained agent on larger 15x15 mazes
  python demo.py --model rew_shaped_s0            # agent without memory, for comparison
  python demo.py --live                           # also play the demo in a window
  python demo.py --list                           # show the included models

Output: demo_output/<model>_<size>x<size>.gif and .mp4 (the MP4 needs ffmpeg; the GIF does not).

Authors: Ania Lobsinger, Arturo Gourentchik, Ezer Patlan (Group 7)
CS 654 Reinforcement Learning, San Diego State University, Fall 2026
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from maze_rl import TEST_SEEDS, MazeEnv                # noqa: E402
from maze_rl.evaluate import sb3_act_fn                # noqa: E402
from maze_rl.loading import load_run                   # noqa: E402

# Included models, best first. The first one that exists is the default.
MODELS = {
    "big15_last_s0": "PPO + visit channel + heading, trained on 15x15 (0.996 on held-out 15x15)",
    "lstm_shaped_s0": "Recurrent PPO (LSTM), learned memory, trained on 9x9 (0.990 on held-out 9x9)",
    "visit_loop_s0": "PPO + visit channel + loop penalty, trained on 9x9 (0.92 on held-out 9x9)",
    "rew_shaped_s0": "PPO without memory, trained on 9x9 (0.67 on held-out 9x9), for comparison",
}
BAR = 50          # height of the caption bar above each frame, in pixels
MIN_WIDTH = 480   # small mazes are enlarged (pixel-sharp) to at least this width


def available_models():
    return [m for m in MODELS if os.path.exists(os.path.join(HERE, "runs", m, "model.zip"))]


def caption(frame, lines):
    """Add a dark caption bar with up to two lines of text above a frame."""
    h, w, _ = frame.shape
    k = max(1, -(-MIN_WIDTH // w))                            # integer zoom factor
    maze = Image.fromarray(frame).resize((w * k, h * k), Image.NEAREST)
    img = Image.new("RGB", (w * k, h * k + BAR), (27, 37, 64))
    img.paste(maze, (0, BAR))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=16)
    except TypeError:                    # Pillow < 10.1 has only one default font size
        font = ImageFont.load_default()
    for k, text in enumerate(lines):
        draw.text((10, 6 + 21 * k), text, fill=(255, 255, 255), font=font)
    return np.asarray(img)


def play(act, env_kwargs, maze_seed, k, n, label):
    """Run one episode on a held-out maze; return (frames, solved, steps, shortest)."""
    env = MazeEnv(**env_kwargs, render_mode="rgb_array")      # fresh env (and LSTM state) per maze
    obs, _ = env.reset(seed=maze_seed, options={"maze_seed": maze_seed})
    size = env_kwargs["size"]
    head = f"{label}  |  held-out {size}x{size} maze {k} of {n}"
    frames = [caption(env.render(), [head, f"step 0   (shortest path: {env.shortest} steps)"])]
    done = solved = False
    while not done:
        obs, _, solved, truncated, _ = env.step(int(act(obs[None], [env])[0]))
        done = solved or truncated
        status = f"step {env.steps}   (shortest path: {env.shortest} steps)"
        if solved:
            status = f"SOLVED in {env.steps} steps   (shortest path: {env.shortest})"
        elif truncated:
            status = f"out of time after {env.steps} steps"
        frames.append(caption(env.render(), [head, status]))
    frames += [frames[-1]] * 8                                   # pause on the final frame
    return frames, solved, env.steps, env.shortest


def save_mp4(frames, path, fps):
    """Write frames to an H.264 MP4 with ffmpeg (returns False if ffmpeg is not installed)."""
    if shutil.which("ffmpeg") is None:
        return False
    h, w, _ = frames[0].shape
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
           "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", "-c:v", "libx264", path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    return proc.wait() == 0


def main():
    p = argparse.ArgumentParser(description="Watch a trained agent solve held-out mazes (GIF + MP4).")
    p.add_argument("--model", default=None, help="model name in runs/ (default: best included model)")
    p.add_argument("--size", type=int, default=None, help="maze size (default: the size it was trained on)")
    p.add_argument("--mazes", type=int, default=4, help="number of held-out mazes to play")
    p.add_argument("--first-maze", type=int, default=0, help="index of the first held-out maze (0-499)")
    p.add_argument("--greedy", action="store_true", help="always take the most likely action")
    p.add_argument("--fps", type=int, default=10, help="frames per second of the GIF and movie")
    p.add_argument("--out-dir", default=os.path.join(HERE, "demo_output"))
    p.add_argument("--live", action="store_true", help="also play the demo in a window")
    p.add_argument("--list", action="store_true", help="list the included models and exit")
    a = p.parse_args()

    have = available_models()
    if a.list or not have:
        for m, desc in MODELS.items():
            print(f"{'  ' if m in have else 'x '}{m:16s} {desc}")
        if not have:
            print("\nNo trained models found in runs/. Train one first, e.g. see README section 3.")
        return
    name = a.model or have[0]
    run_dir = name if os.path.isdir(name) else os.path.join(HERE, "runs", name)

    # load the trained agent and the environment settings it was trained with
    model, cfg, env_kwargs = load_run(run_dir, device="cpu")
    act = sb3_act_fn(model, deterministic=a.greedy)
    env_kwargs["size"] = a.size or env_kwargs["size"]
    size = env_kwargs["size"]
    label = os.path.basename(os.path.normpath(run_dir))
    print(f"model: {label} ({MODELS.get(label, cfg['algo'])})")
    print(f"playing {a.mazes} held-out {size}x{size} mazes ({'greedy' if a.greedy else 'sampled'} actions)\n")

    frames, solved = [], 0
    seeds = TEST_SEEDS[a.first_maze:a.first_maze + a.mazes]
    for k, s in enumerate(seeds, 1):
        f, ok, steps, shortest = play(act, env_kwargs, s, k, len(seeds), label)
        frames += f
        solved += ok
        print(f"  maze {k} (seed {s}): {'solved' if ok else 'not solved'} in {steps} steps, shortest path {shortest}")
    print(f"\nsolved {solved} of {len(seeds)} mazes")

    # save the GIF and the MP4 movie
    os.makedirs(a.out_dir, exist_ok=True)
    base = os.path.join(a.out_dir, f"{label}_{size}x{size}")
    imgs = [Image.fromarray(f) for f in frames]
    imgs[0].save(base + ".gif", save_all=True, append_images=imgs[1:], duration=int(1000 / a.fps), loop=0)
    print(f"saved {base}.gif")
    if save_mp4(frames, base + ".mp4", a.fps):
        print(f"saved {base}.mp4")
    else:
        print("ffmpeg not found, so no MP4 was written (the GIF has the same animation)")

    # optional: play the frames in a window
    if a.live:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6.6))
        ax.axis("off")
        im = ax.imshow(frames[0])
        for f in frames:
            if not plt.fignum_exists(fig.number):
                break
            im.set_data(f)
            plt.pause(1 / a.fps)
        plt.show()


if __name__ == "__main__":
    main()
