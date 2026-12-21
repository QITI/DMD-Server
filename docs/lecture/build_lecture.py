"""Build the narrated lecture video from part*.tex.

Source format (part1.tex, part2.tex, ... in order):
    %% SLIDE
    %% CHAPTER: Chapter name          (optional; starts a chapter)
    \\begin{frame}{...} ... \\end{frame}   (exactly one page, no overlays)
    %% SAY
    Narration text, plain English, written to be spoken.

Steps: slides.tex -> tectonic -> PDF; PDF pages -> PNG (PyMuPDF); narration -> speech (Kokoro, local);
then ffmpeg -> MP4 with chapters and a soft subtitle track, plus an .srt file.

Run with the lecture tools venv:  C:/Users/qiti/tools/lecture/venv/Scripts/python.exe build_lecture.py [--only-slides]
"""
import glob, hashlib, json, os, re, subprocess, sys
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = r"C:/Users/qiti/tools/lecture"
WORK = os.path.join(TOOLS, "work")
TECTONIC = r"C:/Users/qiti/.local/bin/tectonic.exe"
FFMPEG = glob.glob(r"C:/Users/qiti/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg*/*/bin/ffmpeg.exe")[0]
VOICE, SPEED, SR = "af_heart", 1.05, 24000
LEAD, TAIL, GAP = 0.4, 0.8, 0.22            # seconds of silence: before / after a slide, between sentences
FPS = 5
OUT_NAME = "dmd_holography_lecture"


def parse():
    slides, chapter = [], None
    for path in sorted(glob.glob(os.path.join(HERE, "part*.tex"))):
        text = open(path, encoding="utf-8").read()
        for block in text.split("%% SLIDE")[1:]:
            m = re.search(r"^%% CHAPTER:\s*(.+)$", block, re.M)
            new_chapter = m.group(1).strip() if m else None
            if new_chapter:
                chapter = new_chapter
            frame, _, say = block.partition("%% SAY")
            frame = re.sub(r"^%% CHAPTER:.*$", "", frame, flags=re.M).strip()
            say = " ".join(say.split())
            assert frame.startswith("\\begin{frame}") and frame.endswith("\\end{frame}"), path
            assert say, "empty narration in %s" % path
            assert "\\pause" not in frame and "<" not in frame.split("}", 1)[0], "overlays not allowed"
            slides.append(dict(frame=frame, say=say, chapter=chapter, new_chapter=bool(new_chapter)))
    return slides


def esc_tex(s):
    return s.replace("&", "\\&").replace("_", "\\_")


def build_pdf(slides):
    os.makedirs(WORK, exist_ok=True)
    pre = open(os.path.join(HERE, "preamble.tex"), encoding="utf-8").read()
    body = []
    for s in slides:
        body.append("\\renewcommand{\\chap}{%s}\n%s\n" % (esc_tex(s["chapter"] or ""), s["frame"]))
    tex = pre + "\n\\begin{document}\n" + "\n".join(body) + "\n\\end{document}\n"
    open(os.path.join(HERE, "slides.tex"), "w", encoding="utf-8").write(tex)
    r = subprocess.run([TECTONIC, "--keep-logs", "--outdir", WORK, "slides.tex"], cwd=HERE,
                       capture_output=True, text=True)
    errs = [l for l in (r.stdout + r.stderr).splitlines() if "error" in l.lower() or "overfull" in l.lower()]
    print("\n".join(errs[:40]))
    if r.returncode:
        sys.exit("tectonic failed")
    import fitz
    doc = fitz.open(os.path.join(WORK, "slides.pdf"))
    assert doc.page_count == len(slides), "pages %d != slides %d (a frame overflowed?)" % (doc.page_count, len(slides))
    pngs = []
    for i, page in enumerate(doc):
        zoom = 1920 / page.rect.width
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        p = os.path.join(WORK, "slide_%03d.png" % i)
        pix.save(p)
        pngs.append(p)
    return pngs


def sentences(text):
    parts = re.split(r"(?<=[.!?;:])\s+(?=[A-Z0-9\"(])", text)
    return [p.strip() for p in parts if p.strip()]


def speak(slides):
    from kokoro_onnx import Kokoro
    k = Kokoro(os.path.join(TOOLS, "kokoro-v1.0.onnx"), os.path.join(TOOLS, "voices-v1.0.bin"))
    cache = os.path.join(WORK, "tts_cache"); os.makedirs(cache, exist_ok=True)
    out = []
    for i, s in enumerate(slides):
        segs = []
        for sent in sentences(s["say"]):
            key = hashlib.sha1(("%s|%s|%s" % (VOICE, SPEED, sent)).encode()).hexdigest()[:16]
            p = os.path.join(cache, key + ".wav")
            if not os.path.exists(p):
                audio, sr = k.create(sent, voice=VOICE, speed=SPEED, lang="en-us")
                assert sr == SR
                sf.write(p, audio, SR)
            a, _ = sf.read(p, dtype="float32")
            segs.append((sent, trim(a)))
        out.append(segs)
        print("slide %d/%d" % (i + 1, len(slides)), end="\r")
    print()
    return out


def trim(a, thr=0.004, keep=0.04):
    idx = np.flatnonzero(np.abs(a) > thr)
    if idx.size == 0:
        return a
    k = int(keep * SR)
    return a[max(idx[0] - k, 0): idx[-1] + k]


def fmt_srt(t):
    h, r = divmod(t, 3600); m, s = divmod(r, 60)
    return "%02d:%02d:%06.3f" % (h, m, s)


def assemble(slides, pngs, speech):
    audio, durs, srt, chapters, t = [], [], [], [], 0.0
    for i, segs in enumerate(speech):
        start = t
        if slides[i]["new_chapter"] or i == 0:
            chapters.append((start, slides[i]["chapter"] or "Start"))
        audio.append(np.zeros(int(LEAD * SR), np.float32)); t += LEAD
        for j, (sent, a) in enumerate(segs):
            srt.append((t, t + len(a) / SR, sent))
            audio.append(a); t += len(a) / SR
            if j < len(segs) - 1:
                audio.append(np.zeros(int(GAP * SR), np.float32)); t += GAP
        audio.append(np.zeros(int(TAIL * SR), np.float32)); t += TAIL
        durs.append(t - start)
    wav = os.path.join(WORK, "narration.wav")
    sf.write(wav, np.concatenate(audio), SR)
    total = t
    lst = os.path.join(WORK, "images.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for p, d in zip(pngs, durs):
            f.write("file '%s'\nduration %.4f\n" % (p.replace("\\", "/"), d))
        f.write("file '%s'\n" % pngs[-1].replace("\\", "/"))
    srt_path = os.path.join(HERE, OUT_NAME + ".srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        for n, (a, b, s) in enumerate(srt, 1):
            f.write("%d\n%s --> %s\n%s\n\n" % (n, fmt_srt(a).replace(".", ","), fmt_srt(b).replace(".", ","), s))
    meta = os.path.join(WORK, "chapters.txt")
    with open(meta, "w", encoding="utf-8") as f:
        f.write(";FFMETADATA1\ntitle=Binary DMD Holography for Low-Crosstalk Trapped-Ion Addressing (lecture)\n"
                "comment=Narrated lecture on the QITI Lab monograph. All results are simulation.\n")
        for n, (a, name) in enumerate(chapters):
            b = chapters[n + 1][0] if n + 1 < len(chapters) else total
            f.write("[CHAPTER]\nTIMEBASE=1/1000\nSTART=%d\nEND=%d\ntitle=%s\n" % (a * 1000, b * 1000, name))
    mp4 = os.path.join(HERE, OUT_NAME + ".mp4")
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", wav,
           "-i", meta, "-i", srt_path, "-map", "0:v", "-map", "1:a", "-map", "3:s", "-map_metadata", "2",
           "-map_chapters", "2", "-vf", "scale=1920:1080:flags=lanczos,setsar=1", "-c:v", "libx264", "-preset", "slow", "-tune", "stillimage", "-crf", "24",
           "-pix_fmt", "yuv420p", "-r", str(FPS), "-fps_mode", "cfr", "-c:a", "aac", "-b:a", "64k", "-ac", "1",
           "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", "-movflags", "+faststart",
           "-t", "%.3f" % total, mp4]
    subprocess.run(cmd, check=True)
    toc = [dict(start=fmt_srt(a)[:8], chapter=name) for a, name in chapters]
    json.dump(dict(total_seconds=round(total, 1), slides=len(slides), chapters=toc),
              open(os.path.join(HERE, OUT_NAME + "_chapters.json"), "w"), indent=1)
    print("video %.1f min, %d slides, %d chapters -> %s (%.1f MB)" %
          (total / 60, len(slides), len(chapters), mp4, os.path.getsize(mp4) / 1e6))


if __name__ == "__main__":
    slides = parse()
    print(len(slides), "slides,", sum(len(s["say"].split()) for s in slides), "words of narration")
    pngs = build_pdf(slides)
    if "--only-slides" in sys.argv:
        sys.exit(0)
    assemble(slides, pngs, speak(slides))
