"""Render slides, synthesise narration with Windows SAPI, and assemble an MP4."""
import os, subprocess, wave, textwrap, shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import imageio_ffmpeg
from content import SLIDES

OUT = r"E:\Projects\Temp\demo_video"
SL = os.path.join(OUT, "slides")
AU = os.path.join(os.path.dirname(__file__), "audio")
os.makedirs(SL, exist_ok=True); os.makedirs(AU, exist_ok=True)
FF = imageio_ffmpeg.get_ffmpeg_exe()

BG, INK, MUTED, ACC, LINE = "#f7f8fa", "#18212b", "#5a6675", "#1f5f8b", "#dde2e8"
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]


def render(i, s):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    fig.add_artist(plt.Rectangle((0, 0.965), 1, 0.035, color=ACC, transform=fig.transFigure))
    fig.text(0.06, 0.88, s["kicker"].upper(), fontsize=20, color=ACC, weight="bold")
    fig.text(0.06, 0.80, s["title"], fontsize=44, color=INK, weight="bold")
    fig.text(0.94, 0.04, f"Team Xception · {i + 1}/{len(SLIDES)}", fontsize=16, color=MUTED, ha="right")
    if "image" in s:
        img = mpimg.imread(s["image"])
        h, w = img.shape[:2]
        box_w, box_h = 0.96, 0.72
        ar = (w / h) * (10.8 / 19.2)
        bw, bh = (box_w, box_w / ar) if box_w / ar <= box_h else (box_h * ar, box_h)
        ax = fig.add_axes([0.5 - bw / 2, 0.05 + (box_h - bh) / 2, bw, bh]); ax.imshow(img); ax.axis("off")
    if "bullets" in s:
        y = 0.66
        for b in s["bullets"]:
            lines = textwrap.wrap(b, 72)
            fig.text(0.07, y, "■", fontsize=18, color=ACC, va="top")
            fig.text(0.10, y, "\n".join(lines), fontsize=31, color=INK, va="top", linespacing=1.3)
            y -= 0.053 * len(lines) + 0.055
    if "table" in s:
        rows = s["table"]; ncol = len(rows[0])
        xs = [0.07, 0.33, 0.62] if ncol == 3 else [0.07 + k * 0.3 for k in range(ncol)]
        y = 0.64
        for r, row in enumerate(rows):
            for c, cell in enumerate(row):
                fig.text(xs[c], y, cell, fontsize=28 if r else 24, color=MUTED if r == 0 else (ACC if c == ncol - 1 and r else INK),
                         weight="bold" if (r == 0 or c == ncol - 1) else "normal", va="top")
            fig.add_artist(plt.Line2D([0.06, 0.94], [y - 0.075, y - 0.075], color=LINE, lw=1.5, transform=fig.transFigure))
            y -= 0.11
        if s.get("note"):
            fig.text(0.07, y - 0.02, s["note"], fontsize=20, color=MUTED, va="top")
    p = os.path.join(SL, f"slide_{i + 1:02d}.png")
    fig.savefig(p, facecolor=BG); plt.close(fig)
    return p


def speak(i, text):
    wav = os.path.join(AU, f"s{i + 1:02d}.wav")
    txt = os.path.join(AU, f"s{i + 1:02d}.txt")
    open(txt, "w", encoding="utf-8").write(text)
    ps = ("Add-Type -AssemblyName System.Speech; $s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$s.SelectVoice('Microsoft David Desktop'); $s.Rate=0; "
          f"$s.SetOutputToWaveFile('{wav}'); $s.Speak([IO.File]::ReadAllText('{txt}')); $s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    with wave.open(wav) as w:
        return wav, w.getnframes() / w.getframerate()


def main():
    segs, total, script = [], 0.0, []
    for i, s in enumerate(SLIDES):
        png = render(i, s)
        wav, dur = speak(i, s["say"])
        seg = os.path.join(AU, f"seg{i + 1:02d}.mp4")
        hold = dur + 0.8
        subprocess.run([FF, "-y", "-loglevel", "error", "-loop", "1", "-i", png, "-i", wav,
                        "-af", "apad=pad_dur=0.8", "-t", f"{hold:.2f}", "-c:v", "libx264", "-tune", "stillimage",
                        "-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "160k", "-ar", "44100", seg], check=True)
        segs.append(seg)
        script.append(f"## {i + 1}. {s['title']}  ({total:4.0f}s - {total + hold:4.0f}s)\n\n{s['say']}\n")
        total += hold
        print(f"slide {i + 1}: {hold:.1f}s")
    lst = os.path.join(AU, "list.txt")
    open(lst, "w").write("".join(f"file '{p}'\n" for p in segs))
    mp4 = os.path.join(OUT, "Xception_Datathon_demo_draft.mp4")
    subprocess.run([FF, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", mp4], check=True)
    words = sum(len(s["say"].split()) for s in SLIDES)
    open(os.path.join(OUT, "narration_script.md"), "w", encoding="utf-8").write(
        "# Datathon demo video: narration script\n\n"
        f"Total about {total / 60:.1f} minutes ({words} words). Read it in your own voice over the slides in `slides/`.\n\n"
        + "\n".join(script))
    print(f"TOTAL {total:.1f}s, {words} words -> {mp4}")


if __name__ == "__main__":
    main()
