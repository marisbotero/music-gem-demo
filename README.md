# MIT 6.S191 Music Generation (Docker, no notebooks)

This demo **reproduces Lab 1 – Part 2 (Music Generation with RNNs)** from the MIT 6.S191 course
**without notebooks**. It trains a small char‑RNN on the Irish ABC dataset and writes a generated
`generated.abc` and `generated.wav`.

> Based on the official labs and package: `mitdeeplearning` (PyPI)【PyPI】.

## Why this matters (talk track)
- Notebooks often hide **environment drift** (TensorFlow/CUDA/OS tools like `abcmidi`/`timidity`).  
- With Docker we **pin** everything: base image, Python, pip packages, and OS tools.  
- Anyone can run the same steps with: `docker build` + `docker run` — reproducible and shareable.

## Quickstart

```bash
# 1) Build
docker build -t musicgen-mit ./app

# 2) Run training + sampling (few epochs)
#    - Mount ./outputs to collect results
docker run --rm -v "$(pwd)/outputs:/outputs" musicgen-mit

# Optional: tune via env vars
docker run --rm -v "$(pwd)/outputs:/outputs" \
  -e EPOCHS=5 -e RNN_UNITS=512 -e TEMPERATURE=0.9 musicgen-mit
```

Outputs appear in `./outputs`:
- `musicgen_model.keras`
- `generated.abc`
- `generated.wav`

## Notes
- CPU TensorFlow is used for portability. Switch to GPU by basing on `tensorflow/tensorflow:2.15.0-gpu`.
- The ABC dataset and audio tools come from the `mitdeeplearning` package itself. No downloads needed.

## Files
- `Dockerfile` – pinned system + pip deps, runs the experiment headless
- `requirements.txt` – pins `mitdeeplearning`, `tensorflow-cpu`, `numpy`, `tqdm`
- `run_musicgen.py` – minimal reimplementation of the notebook logic

## Attribution
- MIT 6.S191 labs & package: https://github.com/MITDeepLearning/introtodeeplearning
- PyPI: https://pypi.org/project/mitdeeplearning/
