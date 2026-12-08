#!/usr/bin/env python3
"""Generate full-script story audio with 3arab-TTS inside Colab.

Run after the setup cell (uv sync) has finished:

    !curl -sL -o /content/gen_story.py https://raw.githubusercontent.com/rka78644-cmd/fajr-tts-colab/main/gen_story.py
    !cd /content/3arab-TTS && uv run python /content/gen_story.py 6 7 8

It pulls each story's own script (isnad + matn + source line + additions + meaning)
from the app manifest, splits it into short sentences, generates every sentence
on its own, joins them into one mp3, and copies the mp3 + a zip of the sentences
to /content/drive/MyDrive/fajr-out when Drive is mounted.
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zipfile

REPO = "/content/3arab-TTS"
OUT = "/content/out"
MANIFEST = "https://fajr-push.rka78644.workers.dev/hikayat/index.json"
MODEL = "sherif1313/3arab-TTS-500M-v2-VoiceDesign"
CODEC = "sherif1313/DACVAE-Arabic-32dim"
CAPTION = "يتحدث بصوت قوي وحازم مثل الرواية العربية. أجواء جدية ومهيبه"
NUM_STEPS = 40
TARGET = 90
DRIVE_DIR = "/content/drive/MyDrive/fajr-out"


def norm(text):
    return re.sub(r"\s+", " ", text).strip()


def hard_wrap(piece, limit=180):
    words, out, buf = piece.split(), [], ""
    for w in words:
        if buf and len(buf) + len(w) + 1 > limit:
            out.append(buf)
            buf = w
        else:
            buf = (buf + " " + w).strip()
    if buf:
        out.append(buf)
    return out


def split_text(text, target=TARGET):
    text = norm(text)
    parts = re.split(r"(?<=[.!؟])\s+", text)
    pieces = []
    for p in parts:
        if len(p) <= target * 1.35:
            pieces.append(p)
        else:
            pieces.extend(re.split(r"(?<=[،:؛])\s+", p))
    chunks, buf = [], ""
    for p in pieces:
        if not p.strip():
            continue
        if buf and len(buf) + len(p) + 1 > target * 1.25:
            chunks.append(buf.strip())
            buf = p
        else:
            buf = (buf + " " + p).strip()
    if buf:
        chunks.append(buf.strip())
    final = []
    for c in chunks:
        final.extend(hard_wrap(c) if len(c) > 180 else [c])
    return final


def join_audio(d, chd):
    normd = os.path.join(d, "norm")
    os.makedirs(normd, exist_ok=True)
    wavs = sorted(
        os.path.join(chd, f) for f in os.listdir(chd) if f.endswith(".wav")
    )
    norm_files = []
    for w in wavs:
        o = os.path.join(normd, os.path.basename(w))
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", w, "-ar", "48000", "-ac", "1",
             "-c:a", "pcm_s16le", o],
            check=True,
        )
        norm_files.append(o)
    sil = os.path.join(normd, "sil.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono",
         "-t", "0.35", "-c:a", "pcm_s16le", sil],
        check=True,
    )
    lst = os.path.join(d, "list.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for w in norm_files:
            f.write("file '%s'\n" % w)
            f.write("file '%s'\n" % sil)
    return norm_files, lst


def main(nums):
    man = json.load(urllib.request.urlopen(MANIFEST, timeout=60))
    by = {s["n"]: s for s in man["stories"]}
    os.makedirs(OUT, exist_ok=True)
    for n in nums:
        s = by[n]
        text = " ".join(norm(c["text"]) for c in s["timingData"]["chunks"])
        chunks = split_text(text)
        d = os.path.join(OUT, "s%02d" % n)
        chd = os.path.join(d, "chunks")
        os.makedirs(chd, exist_ok=True)
        print("=== story %d: %s | %d chars | %d sentences"
              % (n, s["title"], len(text), len(chunks)), flush=True)
        t0 = time.time()
        for i, ch in enumerate(chunks, 1):
            wav = os.path.join(chd, "%02d.wav" % i)
            if os.path.exists(wav) and os.path.getsize(wav) > 2000:
                print("skip %d/%d" % (i, len(chunks)), flush=True)
                continue
            print("> %d/%d ..." % (i, len(chunks)), flush=True)
            subprocess.run(
                ["uv", "run", "python", "infer.py",
                 "--hf-checkpoint", MODEL,
                 "--codec-repo", CODEC,
                 "--text", ch,
                 "--caption", CAPTION,
                 "--no-ref",
                 "--output-wav", wav,
                 "--model-device", "cuda",
                 "--codec-device", "cuda",
                 "--num-steps", str(NUM_STEPS),
                 "--cfg-scale-text", "3.0",
                 "--cfg-scale-caption", "4.0",
                 "--trim-tail"],
                cwd=REPO,
                check=True,
            )
        norm_files, lst = join_audio(d, chd)
        full = os.path.join(d, "story.wav")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst,
             "-c:a", "pcm_s16le", full],
            check=True,
        )
        mp3 = os.path.join(d, "story-%02d.mp3" % n)
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", full, "-codec:a", "libmp3lame",
             "-q:a", "2", mp3],
            check=True,
        )
        dur = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", mp3],
            capture_output=True, text=True,
        ).stdout.strip()
        print("OK story %d: %.0f sec, %d sentences, %.0f s compute"
              % (n, float(dur), len(norm_files), time.time() - t0), flush=True)
        zp = os.path.join(d, "story-%02d-chunks.zip" % n)
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(mp3, arcname=os.path.basename(mp3))
            for w in norm_files:
                z.write(w, arcname="chunks/" + os.path.basename(w))
        if os.path.isdir("/content/drive/MyDrive"):
            os.makedirs(DRIVE_DIR, exist_ok=True)
            for f in (mp3, zp):
                subprocess.run(["cp", f, DRIVE_DIR], check=True)
            print("copied story %d to Drive" % n, flush=True)
        else:
            print("Drive not mounted; files stay in %s" % d, flush=True)
    print("DONE")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
