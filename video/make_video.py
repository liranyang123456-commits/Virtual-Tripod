"""Synthesize narration per slide and assemble the submission video.

Inputs: slides/sNN.png (exported from VirtualTripod_IJCV.pptx), narration.txt
(one block per slide, separated by '==='). Output: VirtualTripod_IJCV.mp4.
"""
import asyncio
import subprocess
from pathlib import Path

import edge_tts
import imageio_ffmpeg

HERE = Path(__file__).resolve().parent
FF = imageio_ffmpeg.get_ffmpeg_exe()
VOICE = "en-US-AndrewNeural"
RATE = "+13%"
PAD = 0.4  # seconds of silence after each slide


def duration(path):
    r = subprocess.run([FF, "-i", str(path)], capture_output=True, text=True)
    for line in r.stderr.splitlines():
        if "Duration:" in line:
            h, m, s = line.split("Duration:")[1].split(",")[0].strip().split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    raise RuntimeError(path)


async def tts(text, out):
    await edge_tts.Communicate(text, VOICE, rate=RATE).save(str(out))


def main():
    blocks = [b.strip() for b in (HERE / "narration.txt").read_text(encoding="utf-8").split("===")]
    slides = sorted((HERE / "slides").glob("s*.png"))
    assert len(blocks) == len(slides), (len(blocks), len(slides))
    work = HERE / "build"
    work.mkdir(exist_ok=True)
    parts, total = [], 0.0
    for k, (txt, png) in enumerate(zip(blocks, slides), 1):
        mp3 = work / f"a{k:02d}.mp3"
        asyncio.run(tts(txt, mp3))
        d = duration(mp3) + PAD
        total += d
        seg = work / f"v{k:02d}.mp4"
        subprocess.run([FF, "-y", "-loop", "1", "-i", str(png), "-i", str(mp3),
                        "-af", f"apad=pad_dur={PAD}", "-t", f"{d:.3f}",
                        "-vf", "scale=1920:1080,format=yuv420p", "-r", "30",
                        "-c:v", "libx264", "-tune", "stillimage", "-crf", "20",
                        "-c:a", "aac", "-b:a", "160k", "-ar", "48000", str(seg)],
                       check=True, capture_output=True)
        parts.append(seg)
        print(f"slide {k:02d}: {d:5.1f} s")
    lst = work / "list.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
    out = HERE / "VirtualTripod_IJCV.mp4"
    subprocess.run([FF, "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)],
                   check=True, capture_output=True)
    print(f"wrote {out}  total {total/60:.2f} min")


if __name__ == "__main__":
    main()
