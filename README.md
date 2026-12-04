# DL Project 2: LoRA + GRPO for arithmetic reasoning

Qwen2.5-0.5B-Instruct, LoRA adapter (at most 1M trainable params), trained with GRPO (TRL) on 1,800 arithmetic questions.
Built on the course starter kit (first commit is the kit unmodified; see `STARTER_README.md`).

## Layout
| File | What |
|---|---|
| `baseline.py` | Training (`train`) and inference (`predict`). Defaults reproduce the starter baseline. |
| `reward.py` | Fixed answer parser + rewards (`basic` = starter, `shaped` = partial credit). |
| `baseline_fall26.ipynb` | Starter Colab notebook. |
| `train.csv`, `validation.csv`, `test.csv` | Course data. |
| `runs/final/` | Final adapter, `config.json`, `stats.json`, `history.json` (committed). |
| `submission.csv` | Final Kaggle submission. |

## Setup
```bash
# RTX 50-series (Blackwell) needs a CUDA 12.8 build of PyTorch:
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python reward.py   # parser/reward self-test
```

## Reproduce
```bash
# 1. Base model
python baseline.py predict --data validation.csv --output results/base_validation.csv
# 2. Starter baseline (all defaults)
python baseline.py train --steps 150 --output runs/baseline
python baseline.py predict --adapter runs/baseline/adapter --output results/baseline_validation.csv
```
Every training run writes `config.json` (all args incl. seed), `history.json` (TRL logs), and `stats.json` (params, time, peak GPU memory).

## Inference rules followed
Single greedy completion, at most 128 new tokens, fixed prompt (`reward.messages`) and parser (`reward.parse_answer`); prompt never sees row id or difficulty.

## Training flags
`--rank --alpha --targets` (LoRA), `--lr --steps --seed`, `--num-gen` (group size G), `--accum` (completions per step = 2*accum), `--temperature --beta` (KL), `--max-completion`, `--reward basic|shaped`, `--curriculum` (easy to hard, no shuffle), `--prompt basic|steps` (prediction reuses the training prompt from the run config).
