# Lab 08 — The learner that remembers

Narxoz University — AI Course

## Setup
Python 3.12 is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# Linux/macOS/Codespaces: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Commands

```bash
python -m shoplearn train --fee 200 --days 1000 --seed 0 --out checkpoint.json
python -m shoplearn evaluate checkpoint.json
python -m shoplearn train --fee 200 --days 1000 --seed 0 --out checkpoint.json --resume checkpoint.json
python -m shoplearn compare --fee 200 --days 1000 --n-seeds 2
```

`train --days N` adds N new shop-days. A checkpoint stores the Q table, visit counts,
environment state and random-generator states so training can continue without replay.
`evaluate` prints one JSON object. `compare` compares the three routes from Lab 07.

## Tests
```bash
python -m pytest -q
```
