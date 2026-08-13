# MotionAI

MotionAI is a Python 3.10 project for generating 3D human motion from text and
rendering the result as an MP4 video.

The initial technical proof will integrate MoMask through a replaceable
text-to-motion backend. The application core will remain independent from the
model implementation so another backend, such as MDM, can be added later.

## Initial scope

- Input: an English text prompt.
- Model: pretrained text-to-motion weights.
- Internal motion format: `float32[frames, 22, 3]` at 20 FPS.
- Public output: MP4 stick-figure animation.
- Technical artifacts: NPY motion data and JSON metadata.
- Target hardware: NVIDIA GeForce RTX 3050 with 8 GB VRAM.
- Runtime: Python 3.10 on Windows, batch size 1.

## Project layout

```text
configs/             Application and backend configuration
src/motionai/        MotionAI Python package
tests/               Automated tests
scripts/             Maintenance and proof-of-concept scripts
checkpoints/         Local model weights (not committed)
data/                Local model assets (not committed)
outputs/             Generated artifacts (not committed)
```

## Current status

The project skeleton and metadata are in place. Dependencies and pretrained
weights are intentionally not installed yet.

## Environment

Create the local virtual environment from PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -m pip --version
```

## Technical-proof dependencies

The proof uses PyTorch 2.1.2 with its CUDA 12.1 runtime. This CUDA runtime is
bundled with the PyTorch wheel and is compatible with the installed NVIDIA
driver; a separate CUDA Toolkit installation is not required.

Install dependencies only inside the activated `.venv`. PyTorch and OpenAI
CLIP are intentionally installed separately from `requirements/poc.txt`
because they come from dedicated package sources.

The technical proof uses `imageio-ffmpeg`, so a system-wide FFmpeg installation
is not required at this stage.

Third-party model sources, checkpoints, and runtime caches are kept below
`data/momask` and `checkpoints/momask`; they are not committed to Git.

## Tests

Run the fast test suite with:

```powershell
python -m pytest -m "not integration"
```

Real-model tests are opt-in because they load local checkpoints and use the
GPU when available:

```powershell
$env:MOTIONAI_RUN_INTEGRATION = "1"
python -m pytest -m integration
Remove-Item Env:MOTIONAI_RUN_INTEGRATION
```

## Local application

After installing the optional UI dependencies, launch MotionAI with:

```powershell
motionai app
```

The interface opens on `http://127.0.0.1:7860`, is not shared publicly, keeps
MoMask loaded between generations, and processes one GPU generation at a time.

Foot-contact correction is enabled by default. It detects planted ankles and
toes, locks them during contact, smooths contact transitions, and applies
full-body inverse kinematics to preserve bone lengths. The interface exposes a
checkbox to compare corrected and raw generations, while `metadata.json`
records sliding measurements before and after correction.

On Windows, the project launcher can be used directly:

```powershell
.\Start-MotionAI.ps1
```

Use `-Port 7861` to select another local port.
