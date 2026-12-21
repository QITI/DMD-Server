# Narrated lecture on the monograph

`dmd_holography_lecture.mp4` is a narrated slide lecture that walks through
[`../unified_dmd_holography_monograph.pdf`](../unified_dmd_holography_monograph.pdf)
(edition of 21 December 2026) in the order of its five parts. It runs 72 minutes in 18 chapters. **Every performance number in it is a
simulation result**, taken from the monograph; nothing has yet been measured on a camera or on ions.

| File | What it is |
|---|---|
| `dmd_holography_lecture.mp4` | The video: 1920 x 1080 slides, spoken narration, chapter markers, a soft English subtitle track |
| `dmd_holography_lecture.srt` | The narration as subtitles (also usable as a transcript) |
| `dmd_holography_lecture_chapters.json` | Chapter start times |
| `slides.pdf` | The slides alone |
| `part1.tex` ... `part6.tex` | Source: each slide (Beamer frame) followed by its narration text |
| `preamble.tex`, `build_lecture.py` | Slide style and the build script |

## How it was made

- Slides: LaTeX Beamer, built with tectonic (the only LaTeX engine on the lab PC). Figures are those of
  `../figures/`; diagrams and tables follow the monograph.
- Voice: Kokoro-82M (voice `af_heart`), an open neural text-to-speech model run locally through
  `kokoro-onnx`; the narration text never left the PC. It is a synthetic voice.
- Video: ffmpeg (H.264 at 5 frames per second, since the slides are static; AAC mono audio).

## Rebuilding

The tools live outside the repositories, in `C:\Users\qiti\tools\lecture` (a separate Python venv with
`kokoro-onnx`, `soundfile`, `pymupdf`, plus the Kokoro model files); ffmpeg was installed with winget
(`Gyan.FFmpeg`). After editing a `part*.tex` file:

```powershell
C:\Users\qiti\tools\lecture\venv\Scripts\python.exe build_lecture.py
```

`--only-slides` builds and renders the slides without speech or video. Speech is cached per sentence,
so a rebuild only synthesizes changed sentences.

Made with Claude (Anthropic) through Claude Code on 21 December 2026.
