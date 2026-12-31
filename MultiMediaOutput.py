import glob
import os
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")  # Draw to files only, no windows
import matplotlib.pyplot as plt
import pandas

from KEYS import video_length

METRICS = {
    "average_scores": ("Average Scores Over Phases", "Average Score"),
    "high_tiles": ("High Tile Over Phases", "Average High Tile"),
    "moves_per_game": ("Moves Per Game Over Phases", "Average Moves"),
    "win_rates": ("Win Rate Over Phases", "Games Reaching 2048"),
    }


def save_plot(run, metric, phase):
    data = pandas.read_csv(f"Outputs/{run}/{metric}.csv", index_col=0).iloc[:, 0]
    title, ylabel = METRICS[metric]
    plt.figure(figsize=(10, 6))
    plt.scatter(data.index, data, s=12)
    plt.plot(data.index, data.rolling(10, min_periods=1).mean(), color="red", label="10-phase average")
    plt.title(title)
    plt.xlabel("Phase")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.savefig(f"Outputs/{run}/images/{metric}/{phase:06d}.png")
    plt.close()


def save_video(run, metric):
    """Turns a metric's plots into a video. Does nothing without ffmpeg (`brew install ffmpeg`)."""
    images = f"Outputs/{run}/images/{metric}/*.png"
    count = len(glob.glob(images))
    if shutil.which("ffmpeg") is None or count < 2:
        return
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(max(1, count / video_length)),
        "-pattern_type", "glob", "-i", images,
        "-vf", "scale=1280:-2",
        "-pix_fmt", "yuv420p",
        os.path.join("Outputs", run, f"{metric}.mp4"),
        ], check=True)
