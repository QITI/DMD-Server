# Step C: Live DLP9000 Hardware Stress-Test Report

- GPU: torch 2.15.0+cu132, NVIDIA GeForce RTX 5060 Ti
- `pySLM2` loaded from: `C:\Users\qiti\Desktop\DMD\pySLM2-pytorch\pySLM2\__init__.py`
- Hardware connected: **True**
- Resolution: 2560x1600, DDR capacity: 16777 frames
- ALP PCB Temperature: 32.25 C
- Peak GPU memory (unified `5_of_9` w/ `refine_k=400`): **621.6 MiB**
- Unified `5_of_9` (FreePhase + IonSite + Rank1) wall time: **1.776 s** (CF red=1.91x), pack+unpack round-trip: **1.85 ms**, md5=`3ff75dfbca85`

## End-to-End 20-Frame Sequence Preparation (`prepare_flut_sequence`, 2000-entry FLUT)

| Method | Compute (19 active + 1 OFF) [s] | ALP Upload (`upload_sequence`) [s] | FLUT Program (2000 entries) [s] | Total Cold Prep [s] | Warm Cache Prep [s] |
|---|---:|---:|---:|---:|---:|
| IFTA N=2000, s=1.0 | 32.072 | 0.424 | 0.006 | 32.502 | 0.507 |
| Gradient N=500, s=1.3 | 10.999 | 0.427 | 0.005 | 11.431 | 0.462 |
| Gradient N=300, s=1.3 | 7.292 | 0.396 | 0.006 | 7.694 | 0.476 |

## ALP Upload & Min Picture Time Scaling

| Frames Uploaded | Payload (1-bit packed) [MB] | `uint8` Buffer (`SeqPut`) [MB] | Upload Time [s] | Effective Rate [frames/s] |
|---:|---:|---:|---:|---:|
| 1 | 0.51 | 4.1 | 0.027 | 37.6 |
| 10 | 5.12 | 41.0 | 0.231 | 43.3 |
| 20 | 10.24 | 81.9 | 0.433 | 46.2 |
| 50 | 25.60 | 204.8 | 1.102 | 45.4 |

- Reported `ALP_MIN_PICTURE_TIME`: **90 us** (11111.1 Hz max frame rate)
- Post-test DDR status: {'total_frames': 16777, 'available_frames': 16727, 'loaded_frames': 50}
