# DL Project 2: LoRA + GRPO for arithmetic reasoning

Qwen2.5-0.5B-Instruct, LoRA adapter (at most 1M trainable params), trained with GRPO (TRL) on 1,800 arithmetic questions.
Built on the course starter kit (first commit is the kit unmodified; see `starter/STARTER_README.md`).

## Layout
| File | What |
|---|---|
| `baseline.py` | Training (`train`), inference (`predict`), sampled scoring (`sample`), self-generated traces (`decompose`), warm start (`sft`), weight averaging (`average`). Defaults reproduce the starter baseline. |
| `reward.py` | Fixed answer parser + rewards (`basic` = starter, `shaped` = partial credit). |
| `data/` | Course data: `train.csv`, `validation.csv`, `test.csv`, and the Kaggle `sample_submission.csv`. |
| `runs/final/` | Final adapter (`adapter/`) with its `config.json`, `stats.json` and `history.json`. |
| `submissions/` | Kaggle submission files, one per model (`submission_<run>.csv`). |
| `starter/` | Course starter kit, unmodified: `STARTER_README.md`, `baseline_fall26.ipynb`. |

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
python baseline.py predict --data data/validation.csv --output results/base_validation.csv
# 2. Starter baseline (all defaults)
python baseline.py train --steps 150 --output runs/baseline
python baseline.py predict --adapter runs/baseline/adapter --output results/baseline_validation.csv
```
Every training run writes `config.json` (all args incl. seed), `history.json` (TRL logs), and `stats.json` (params, time, peak GPU memory).

## Inference rules followed
Single greedy completion, at most 128 new tokens, fixed prompt (`reward.messages`) and parser (`reward.parse_answer`); prompt never sees row id or difficulty.

## Training flags
`--rank --alpha --targets` (LoRA), `--lr --steps --seed`, `--num-gen` (group size G), `--accum` (completions per step = 2*accum), `--temperature --beta` (KL), `--max-completion`, `--reward basic|shaped|format|split|chunk`, `--repeat-hard N` (reweight toward `A * BC - D`), `--curriculum` (easy to hard, no shuffle), `--prompt basic|steps|split|split2|chunk|borrow` (prediction reuses the training prompt from the run config). `decompose --order2` writes practice traces in a second order (A * B0, minus D, plus A * C) for the `order2` prompt; `sft --extra FILE --repeat-extra N` adds them to the warm start. `decompose --vote` (with `--vote-mixed`, `--vote-passes`) writes three-route traces for the `vote` prompt. `sft --repeat-boundary N` and `train --repeat-ids FILE --repeat-ids-n N` give extra weight to the training questions whose last subtraction sits at a hundred boundary (the list is written by `sft` as `boundary_ids.txt`).

## SFT warm start (optional stage)
```bash
# 1. Traces from the model's own outputs: each sub-step of A * BC - D is asked as its own question, the answers are
#    chained into a four-line trace, and a trace is kept only if its final number equals the training label.
python baseline.py decompose --adapter runs/fmt_hard5/adapter --output results/sft_traces.jsonl
# 2. Supervised LoRA warm start on those traces
python baseline.py sft --data results/sft_traces.jsonl --repeat-split 5 --output runs/sft_split
# 3. GRPO from the warm start
python baseline.py train --init-adapter runs/sft_split/adapter --steps 600 --lr 5e-5 --beta 0 --num-gen 8 --temperature 1.0 --max-completion 128 --prompt split --reward split --repeat-hard 5 --output runs/sft_grpo
```

## Temperature-1.3 stage and weight average (avg5_t13)
```bash
# 4. More GRPO from the best GRPO model at sampling temperature 1.3 (seeds 42, 43, 44; the same with --temperature 1.6,
#    and with --steps 600 --num-gen 16 --accum 16, give sharp_t16 and sharp_t13_g16)
python baseline.py train --init-adapter runs/r2_grpo1200_s46/adapter --steps 1200 --lr 5e-5 --beta 0 --num-gen 8 --temperature 1.3 --max-completion 128 --prompt split --reward split --repeat-hard 5 --seed 43 --output runs/sharp_t13_s43
# 5. Average the LoRA weights of adapters fine-tuned from the same adapter: one adapter of the same size (946,176 params)
python baseline.py average --runs runs/sharp_t13 runs/sharp_t13_s43 runs/sharp_t13_s44 runs/sharp_t16 runs/sharp_t13_g16 --output runs/avg5_t13
python baseline.py predict --adapter runs/avg5_t13/adapter --data data/test.csv --max-new-tokens 128 --output submissions/submission_avg5_t13.csv
```
Inference is unchanged: one adapter, one greedy completion per question. The average is taken over training runs, not over predictions.

## Final model
The two submissions selected on Kaggle are `submissions/submission_t13_seed45.csv` (the temperature-1.3 stage with `--seed 45`, a single adapter) and `submissions/submission_avg5_t13.csv` (the weight average above). Both score 0.99761 on the private leaderboard; the single adapter scores 0.99444 on the public one and the average 0.98888. The single adapter is committed in `runs/final/`:
```bash
python baseline.py predict --adapter runs/final/adapter --data data/test.csv --max-new-tokens 128 --output submission.csv
```
The whole chain that produced it, from the base model (each run's seed is the default 42 unless given):
```bash
# GRPO with the split prompt and the format reward (rank 8 on q,v: only used to write the first traces)
python baseline.py train --steps 600 --lr 1e-4 --beta 0.02 --num-gen 8 --temperature 1.0 --max-completion 128 --prompt split --reward format --repeat-hard 5 --output runs/fmt_hard5
# round 1: traces, warm start (rank 7 on q,k,v,o from here on), GRPO
python baseline.py decompose --adapter runs/fmt_hard5/adapter --output sft_traces.jsonl
python baseline.py sft --data sft_traces.jsonl --prompt split --repeat-split 5 --rank 7 --targets q_proj,k_proj,v_proj,o_proj --output runs/sft_qkvo_r7
python baseline.py train --init-adapter runs/sft_qkvo_r7/adapter --steps 600 --lr 5e-5 --beta 0 --num-gen 8 --max-completion 128 --prompt split --reward split --repeat-hard 5 --temperature 1.0 --output runs/sft_qkvo_r7_grpo
# round 2: traces written by the round-1 model, warm start, GRPO
python baseline.py decompose --adapter runs/sft_qkvo_r7_grpo/adapter --output sft_traces_r2.jsonl
python baseline.py sft --data sft_traces_r2.jsonl --prompt split --repeat-split 5 --rank 7 --targets q_proj,k_proj,v_proj,o_proj --seed 46 --output runs/r2_sft_s46
python baseline.py train --init-adapter runs/r2_sft_s46/adapter --steps 1200 --lr 5e-5 --beta 0 --num-gen 8 --max-completion 128 --prompt split --reward split --repeat-hard 5 --temperature 1.0 --seed 46 --output runs/r2_grpo1200_s46
# temperature-1.3 stage: the final adapter
python baseline.py train --init-adapter runs/r2_grpo1200_s46/adapter --steps 1200 --lr 5e-5 --beta 0 --num-gen 8 --max-completion 128 --prompt split --reward split --repeat-hard 5 --temperature 1.3 --seed 45 --output runs/final
```
The submitted file was produced on an A100. Greedy decoding in bf16 is not bit-identical across GPUs: on an RTX 5070 Ti the same adapter gives the same answer on 599 of the 600 test questions.

## Results (validation, n=300; RTX 5070 Ti, seed 42)
| Run | Prompt | Settings | All | Easy | Medium | Hard | Train time |
|---|---|---|---|---|---|---|---|
| Base model | basic | 64 tokens | 46.33% | 95% | 41% | 3% | - |
| Base model | steps | 128 tokens | 9.67% | 20% | 7% | 2% | - |
| Starter baseline | basic | 150 steps, lr 2e-5, G=4, T=0.9 | 48.33% | 97% | 45% | 3% | 3.6 min |
| g8_lr1e-4_basic | basic | 600 steps, lr 1e-4, G=8, T=1.0, 128 tokens | 51.67% | 98% | 51% | 6% | 12.1 min |
| g8_lr1e-4_steps | steps | 600 steps, lr 1e-4, G=8, T=1.0, 128 tokens | 91.67% | 99% | 96% | 80% | 19.2 min |
| g8_lr1e-4_split | split | same as above | 93.33% | 99% | 99% | 82% | 19.4 min |
| fmt_hard5 | split | same, plus `--reward format --repeat-hard 5` | 94.33% | 100% | 100% | 83% | 21.6 min |
| sft_split (SFT only, no GRPO on this adapter) | split | 3 epochs on 1,745 self-generated traces, lr 2e-4 | 97.67% | 98% | 99% | 96% | 13.1 min |
| sft_grpo (GRPO from sft_split) | split | 600 steps, lr 5e-5, G=8, T=1.0, beta 0, `--reward split --repeat-hard 5` | 98.33% | 98% | 100% | 97% | 22.7 min |
| sft_qkvo_r7 (SFT only, A100) | split | same traces; LoRA r=7 on q,k,v,o (946,176 params) | 98.00% | 99% | 100% | 95% | 1.4 min |
| sft_qkvo_r7_grpo (GRPO from sft_qkvo_r7, A100) | split | same GRPO settings as sft_grpo | 98.67% | 99% | 100% | 97% | 32.2 min |
| sft_qkvo_r7_grpo_s43 (seed 43 of the two rows above, A100) | split | SFT only 98.33%, then same GRPO | 98.00% | 100% | 99% | 95% | - |
| sft_qkvo_r7_grpo1200 (GRPO from sft_qkvo_r7, A100) | split | same GRPO settings, 1,200 steps | 99.33% | 100% | 100% | 98% | - |
| sft2_qkvo_r7 (SFT only, round-2 traces from sft_qkvo_r7_grpo: 246/274 kept, A100) | split | LoRA r=7 on q,k,v,o | 99.33% | 100% | 100% | 98% | - |
| sft2_qkvo_r7_grpo (GRPO from sft2_qkvo_r7, A100) | split | same GRPO settings, 600 steps | 99.33% | 100% | 100% | 98% | - |
| sft2_qkvo_r7_grpo1200 (GRPO from sft2_qkvo_r7, A100) | split | same GRPO settings, 1,200 steps | 99.00% | 100% | 99% | 98% | - |
| sft2_qkvo_r7_s43 (SFT only, seed 43, A100) | split | round-2 traces, LoRA r=7 on q,k,v,o | 99.00% | - | - | 97% | - |
| sft2_qkvo_r7_grpo1200_s43 (GRPO from sft2_qkvo_r7_s43, A100) | split | same GRPO settings, 1,200 steps, seed 43 | 99.33% | 99% | 100% | 99% | - |
| sft3_qkvo_r7 (SFT only, round-3 traces: 251/274 kept, A100) | split | LoRA r=7 on q,k,v,o | 98.33% | - | - | 96% | - |
| sft3_qkvo_r7_grpo1200 (GRPO from sft3_qkvo_r7, A100) | split | same GRPO settings, 1,200 steps | 99.00% | 100% | 100% | 97% | - |
| sub_qkvo_r7 / sub_qkvo_r7_s43 (SFT only, two-step subtraction traces: 259/300 kept, `split2` prompt, A100) | split2 | LoRA r=7 on q,k,v,o, seeds 42 / 43 | 97.33% / 99.00% | - | - | 93% / 98% | - |
| sub_qkvo_r7_grpo / sub_qkvo_r7_grpo_s43 (GRPO from the row above, A100) | split2 | 600 steps, `--reward basic --repeat-hard 5`, seeds 42 / 43 | 98.33% / 97.33% | 100% / 99% | 99% / 99% | 96% / 94% | - |
| Warm-start sweep on round-2 traces (SFT only, A100; validation / 1,800 training questions) | split | baseline sft2_qkvo_r7 99.33 / 99.33; lr 4e-4 99.33 / 99.44; 6 epochs 99.00 / 99.39; 6 epochs lr 1e-4 98.67 / 99.39; traces x10, 4 epochs 99.00 / 99.17; batch 8 99.00 / 99.28 | see left | - | - | - | - |
| Adapter layouts in the same sweep (SFT only) | split | q,v+MLP r2 98.33 / 99.11 (6 epochs 98.67 / 99.33); q,k,v,o+up,down r2 98.67 / 98.61; all seven modules r1 98.33 / 99.39 | see left | - | - | - | - |
| hardx_s43 (GRPO from sft2_qkvo_r7_grpo1200_s43 on train_hard.csv: the 30 questions with any wrong sample out of 8, repeated 10x, A100) | split | 600 steps, lr 5e-5, split reward | 99.33% (train 99.44%) | - | - | 98% | - |
| best_grpo_s44 / best_grpo_s45 (round-2 traces, warm start at lr 4e-4, then 1,200 GRPO steps, A100) | split | seeds 44 / 45; SFT only 98.33% / 96.67% | 98.67% / 98.33% (train 99.44% / 99.39%) | - | - | 98% / 96% | - |
| r2_sft_s46 (SFT only, round-2 traces, lr 2e-4, seed 46, A100) | split | LoRA r=7 on q,k,v,o | 99.33% | 100% | 100% | 98% | - |
| **r2_grpo1200_s46** (GRPO from r2_sft_s46, A100) | split | 1,200 steps, lr 5e-5, beta 0, G=8, T=1.0, `--reward split --repeat-hard 5`, seed 46 | **99.67%** (train 99.61%) | 100% | 100% | 99% | - |
| Round-4 traces (`decompose --cover-zero --retries 30`, written by r2_grpo1200_s46: 289 greedy + 5 recovered of 300), SFT only, A100 | split | seeds 46 / 43 / 42, `--repeat-recovered 3` | 99.33% / 96.67% / 99.33% (train 99.78% / 99.00% / 99.83%) | - | - | 99% / 92% / 98% | - |
| r4_grpo1200_s46 / _s43 / _s42 (GRPO from the row above, A100) | split | 1,200 steps, same GRPO settings | 99.33% / 96.67% / 98.67% (train 99.72% / 99.39% / 99.89%) | - | - | 98% / 93% / 97% | - |
| **sharp_t13** (GRPO from r2_grpo1200_s46 at sampling temperature 1.3, A100) | split | 1,200 steps, lr 5e-5, beta 0, G=8, `--reward split --repeat-hard 5` | **100.00%** (train 99.67%; sampled val 4787/4800) | 100% | 100% | 100% | 88.9 min |
| sharp_t16 (same, temperature 1.6) | split | 1,200 steps | 99.67% (train 99.67%; sampled val 4783/4800) | - | - | 99% | - |
| sharp_t13_g16 (same, temperature 1.3, G=16) | split | 600 steps, `--num-gen 16 --accum 16` | 99.33% (train 99.67%; sampled val 4779/4800) | - | - | 99% | - |
| chunk_sft_s46 / chunk_sft_s42 (SFT only, two-digit chunk traces from `decompose --chunk`: 300/300 kept, `chunk` prompt, A100) | chunk | LoRA r=7 on q,k,v,o | 99.67% / 98.33% (train 99.50% / 99.94%; sampled val 4743 / 4709 of 4800) | - | - | 99% / 95% | - |
| chunk_grpo1200_s42 (GRPO from chunk_sft_s42, A100) | chunk | 1,200 steps, `--reward chunk` | 97.67% | - | - | 93% | - |
| sharp_t13_s43 / sharp_t13_s44 (the sharp_t13 stage with seeds 43 / 44, A100) | split | 1,200 steps at temperature 1.3 | 99.67% / 100.00% (train 99.72% / 99.61%; sampled val 4777 / 4760 of 4800) | - | - | 99% / 100% | - |
| sharp2_t13 (a second temperature-1.3 stage, from sharp_t13, A100) | split | 1,200 steps at temperature 1.3, seed 43 | 99.67% (sampled val 4769/4800) | - | - | 99% | - |
| chunk_grpo1200_s46 (GRPO from chunk_sft_s46, A100) | chunk | 1,200 steps, `--reward chunk` | 99.33% (train 99.89%; sampled val 4730/4800) | - | - | 98% | - |
| bor_sft_s46 / bor_sft_s43 (SFT only, round-2 traces, `borrow` prompt: the second worked example has a carry and a borrow, A100) | borrow | LoRA r=7 on q,k,v,o, seeds 46 / 43 | 99.33% / 99.33% | - | - | 98% / 98% | - |
| bor_grpo1200_s46 / _s43 (GRPO from the row above, A100) | borrow | 1,200 steps, same GRPO settings | 99.00% / 99.33% (train 99.50% / 99.61%; sampled val 4737 / 4755 of 4800) | - | - | 97% / 98% | - |
| r2_sft_s47 / r2_sft_s48 (SFT only, round-2 traces, two more seeds, A100) | split | LoRA r=7 on q,k,v,o | 98.67% / 99.00% | - | - | 96% / 97% | - |
| r2_grpo1200_s47 / _s48 (GRPO from the row above, A100) | split | 1,200 steps, same GRPO settings | 99.00% / 98.67% (train 99.44% / 99.61%; sampled val 4727 / 4734) | - | - | 97% / 96% | - |
| sharp_t13_s45 / _s46 / _s47 / _s48 (four more seeds of the temperature-1.3 stage, A100) | split | 1,200 steps at temperature 1.3 | 99.33% / 99.33% / 100.00% / 99.33% (train 99.67% / 99.61% / 99.67% / 99.78%; sampled val 4765 / 4766 / 4771 / 4766) | - | - | 98% / 98% / 100% / 98% | - |
| **avg5_t13** (`average` of sharp_t13, sharp_t13_s43, sharp_t13_s44, sharp_t16, sharp_t13_g16: one adapter, 946,176 params) | split | weight average, no further training | **100.00%** (train 99.78%; sampled val 4788) | 100% | 100% | 100% | - |
| avg3_t13 / avg7_t13 / avg9_t13 (`average` of the three temperature-1.3 seeds 42-44 / all seven seeds / the seven plus sharp_t16 and sharp_t13_g16) | split | weight average | 100.00% each (train 99.78% each; sampled val 4791 / 4781 / 4785) | - | - | 100% | - |
| o2_sft_s46 / _s43 (SFT only: round-2 traces plus 289 practice traces from `decompose --order2`, repeated 3x, A100) | split (practice traces: order2) | LoRA r=7 on q,k,v,o | 99.33% / 99.33% | - | - | 98% / 98% | - |
| o2_grpo1200_s46 / _s43 (GRPO from the row above, A100) | split | 1,200 steps, same GRPO settings | 99.33% / 99.33% (train 99.56% / 99.61%; sampled val 4757 / 4755) | - | - | 98% / 98% | - |
| o2_sharp_s43 / _s44 / _s45 (temperature-1.3 stage from o2_grpo1200_s46) and o2_avg3 (their `average`) | split | 1,200 steps at temperature 1.3 | 99.33% / 99.33% / 99.67%, average 99.67% (train 99.72% / 99.61% / 99.78%, average 99.83%; sampled val 4743 / 4763 / 4771, average 4771) | - | - | 99% / 98% / 99%, average 99% | - |
| vote_sft_s46 / _s43 (SFT only, `vote` prompt: A * BC - D worked three ways on three lines, FINAL is the value two routes share; traces from `decompose --vote` where all three routes reach the label, A100) | vote | LoRA r=7 on q,k,v,o | 99.00% / 99.00% (on every miss the second and third routes repeat the first route's wrong value) | - | - | 97% / 97% | - |
| vote2_sft_s46 / _s43 (SFT only, same plus 72 mixed traces where one route misses; the missed line is context only, A100) | vote | LoRA r=7 on q,k,v,o | 99.00% / 99.67% (routes now differ when one slips; FINAL follows the majority in 6 of 7 such validation questions for seed 46) | - | - | 97% / 99% | - |
| vote2_grpo1200_s46 / _s43 (GRPO from the row above, A100) | vote | 1,200 steps, lr 5e-5, G=8, T=1.0, `--reward basic --repeat-hard 5` | 98.67% / 99.00% (train 99.61% / 99.67%; sampled val 4725 / 4716) | - | - | 96% / 99% | 88 min |
| b5_sft_s46 / _s43 (SFT only: round-5 traces from `decompose --cover-zero --retries 60 --temperature 1.0` written by avg5_t13, 296 of 300 kept; the 64 traces whose last subtraction sits at a hundred boundary repeated 6x with `--repeat-boundary 6`, A100) | split | LoRA r=7 on q,k,v,o | 99.67% / 99.33% | - | - | 100% / 98% | - |
| b5_grpo1200_s46 / _s43 (GRPO from the row above, the same 64 questions repeated 6x with `--repeat-ids`, A100) | split | 1,200 steps, same GRPO settings | 99.33% / 99.33% (train 99.78% / 99.94%; sampled val 4756 / 4746) | - | - | 98% / 98% | - |
| b5_sharp_s43 / _s44 / _s45 (temperature-1.3 stage from b5_grpo1200_s46) and b5_avg3 (their `average`) | split | 1,200 steps at temperature 1.3 | 99.67% / 99.00% / 99.33%, average 99.00% (train 99.83% / 99.94% / 99.94%, average 99.94%; sampled val 4772 / 4740 / 4758, average 4759) | - | - | 99% / 98% / 98%, average 97% | - |
| r2avg_t13_s43 / _s44 / _s45 / _s46 (a second temperature-1.3 stage, started from avg5_t13, RTX 5070 Ti) | split | 1,200 steps at temperature 1.3 | 99.67% / 100.00% / 0.00% / 99.00% (train 99.61% / 99.72% / 0.00% / 99.78%; sampled val 4774 / 4784 / 0 / 4745); seed 45 collapsed early to answering `FINAL: 903` (the prompt's example) for every question | - | - | 99% / 100% / 0% / 97% | 52 to 77 min |
| r2avg3_t13 (`average` of the three healthy seeds 43, 44, 46) | split | weight average | 100.00% (train 99.83%; sampled val 4784) | 100% | 100% | 100% | - |
| comp_sft_s46 / _s43 (SFT only, `comp` prompt: the last subtraction P - D is done with a complement, 100 - D, P - 100, last two digits plus the complement, then added to the hundreds; traces from `decompose --comp` written by avg5_t13, 298 of 300 kept, longest 103 tokens, A100) | comp | LoRA r=7 on q,k,v,o | 99.67% / 99.67% | - | - | - | 2 min |
| comp_grpo1200_s46 / _s43 (GRPO from the row above, A100) | comp | 1,200 steps, lr 5e-5, G=8, T=1.0, `--reward basic --repeat-hard 5` | 99.00% / 98.67% (train 100.00% / 99.83%; sampled val 4751 / 4732) | - | - | - | 86 / 89 min |
| rev_sft_s46 / _s43 against cmp_sft_s46 / _s43 (SFT only on the round-2 traces, same settings; `rev` prompt and `sft --rev`: addition and subtraction lines give the result digits right to left first, `918 - 15: 3 0 9 -> 903`; cmp is the split format, A100) | rev / split | LoRA r=7 on q,k,v,o | rev 95.67% / 97.33% (sampled val 4548 / 4637); split 99.00% / 98.33% (sampled val 4745 / 4715) | - | - | - | 2 min |
| low_sft_s46 against cmp5_sft_s46 (SFT only; `low` prompt and `decompose --low`: no step has a four-digit number, `38 * 7 = 266`, `38 * 9 = 342`, `342 - 46 = 296`, `266 + 29 = 295`, FINAL 2956; traces written by avg5_t13, 295 of 300 kept, longest 60 tokens; cmp5 is the split format on the round-5 traces, A100) | low / split | LoRA r=7 on q,k,v,o | low 96.33% (sampled val 4551); split 99.67% (sampled val 4765) | - | - | - | 2 min |
| low_grpo1200_s46 / _s43 (GRPO from low_sft_s46 / _s43, A100) | low | 1,200 steps, lr 5e-5, G=8, T=1.0, `--reward basic --repeat-hard 5` | 98.33% / 97.00% (train 99.89% / 99.61%; sampled val 4695 / 4655) | - | - | - | 63 / 62 min |
| cmp5_sft_s46 / _s43 (SFT only, split format on the round-5 traces; the reference for the three rows below, A100) | split | LoRA r=7 on q,k,v,o | 99.67% / 99.33% (train 99.89% / 99.72%; sampled val 4765 / 4760) | - | - | - | 2 min |
| steps_sft_s46 / _s43 (same, plus 2,807 one-line practice items from `decompose --routes` through `sft --extra`: the four-digit additions and subtractions on several label-checked routes through each hard training question, 2,169 of 2,417 routes kept) | split | LoRA r=7 on q,k,v,o | 99.00% / 99.33% (train 99.89% / 99.89%; sampled val 4754 / 4756) | - | - | - | 3 min |
| mix_sft_s46 / _s43 (same as cmp5 with `--rank-up k_proj,v_proj`: rank 8 on k and v, rank 7 on q and o, 995,328 parameters) | split | LoRA r=7/8 on q,k,v,o | 100.00% / 99.33% (train 99.94% / 99.83%; sampled val 4781 / 4770) | - | - | - | 2 min |
| mix_grpo1200_s46 / _s43 (GRPO from the row above, A100) | split | 1,200 steps, lr 5e-5, G=8, T=1.0, `--reward basic --repeat-hard 5` | 99.00% / 99.00% (train 99.83% / 99.83%; sampled val 4762 / 4754) | - | - | - | 65 min |

All runs use LoRA r=8 on q_proj, v_proj (540,672 params) on an RTX 5070 Ti unless the row says otherwise. Peak memory 1.2 to 1.4 GiB.

Sampled validation: 16 sampled completions per validation question at temperature 1.0 (`baseline.py sample --data data/validation.csv --k 16`), 4,800 in total; r2_grpo1200_s46 scores 4777/4800. It separates models that tie on greedy accuracy.

Greedy decoding with `--rep-penalty 1.0` gave identical validation accuracy to the model default (1.1) for all five final adapters.
Accuracy on the 1,800 training questions: about 99.2% for the round-2 models (sft2_qkvo_r7_grpo 99.22%, sft2_qkvo_r7_grpo1200_s43 99.17%, sft_qkvo_r7_grpo1200 99.22%), 98.83% / 99.06% for sub_qkvo_r7_grpo / _s43. Most remaining errors are the final four-digit minus two-digit subtraction. The round-4 traces raise accuracy on the training questions (more of them now have a trace) but not on validation, so that gain is memorisation, not a better subtraction step.

Weight averaging: the temperature-1.3 runs all start from r2_grpo1200_s46, so their LoRA weights can be averaged. Every average (3, 5, 7 or 9 adapters) scores 100% on validation and 4781 to 4791 on sampled validation, against 4760 to 4787 for the single runs; more than three adapters gives no further gain.
Negative results from the last sessions: a worked example with a carry and a borrow in the prompt (`borrow`) and extra subtraction practice from a second ordering of the steps (`order2`) both leave validation and sampled validation at or below the plain round-2 recipe, and two more seeds of that recipe (47, 48) score below seed 46.
Three routes in one answer (`vote`): the answer to A * BC - D is worked three ways in one completion (longest trace 108 tokens) and FINAL is the value two routes share. With mixed traces the routes are worked separately and the majority does rescue some slips, but the longer answer costs more than it gains: after GRPO the shared products themselves start to slip (57 * 70 = 4090) and two routes often make the same slip, so validation and sampled validation end below the single-route recipe.
Boundary weighting (round-5 traces): an error analysis showed the remaining slips cluster in final subtractions at a hundred boundary (tens digits of P and D equal or one apart) and in questions the trace filter had dropped. Recovering traces (296 of 300) and weighting those 64 questions raises training accuracy to 99.8 to 99.9% but leaves validation and sampled validation at or below the earlier recipe, so the extra weight is memorised rather than generalised.
Second round of averaging: training again at temperature 1.3 from avg5_t13 and averaging the result (r2avg3_t13) matches avg5_t13 on validation and sampled validation (4784 against 4788), so repeated averaging has levelled off. One of the four seeds collapsed to a constant answer, a known failure of GRPO at high sampling temperature once every sample in a group scores zero.
Complement format (`comp`): rewriting the last subtraction as a complement turns the borrow into a two-digit sum, and the model writes label-checked traces for 298 of the 300 hard training questions. After GRPO it fits the training set (100.00% for seed 46) but is worse on validation (99.00% and 98.67%) and on sampled validation (4751 and 4732 against 4765 to 4788 for the split models): the three extra lines add more places to slip than the borrow they remove. The temperature-1.3 stage was not run for this format.
Right-to-left digits (`rev`): about two thirds of the wrong sampled completions of the best models are additions or subtractions off by a power of ten, which writing the result digits right to left should remove. As a warm start it is clearly worse than the split format trained the same way, so GRPO was not run. Of 252 wrong samples for seed 46, 128 have a wrong digit string (often next to a correct result, so the model still computes left to right and the digit string is an extra thing to get wrong), 79 a wrong product and 18 a wrong flip. 1,771 traces are too few for a LoRA to replace the pretrained way of adding.
No four-digit step (`low`): in 19,200 sampled completions of the best models, additions and subtractions with at most three digits were never wrong (0 of 1,196) while those with a four-digit number were wrong 1.2% to 1.9% of the time, so this format keeps every step at three digits and joins the last digit on at the end. As a warm start it is clearly worse than the split format. GRPO then fits the training questions (99.89% for seed 46) but validation stays at 98.33% and 97.00%, so the procedure is memorised more than learned. Of 249 wrong samples, 61 are easy questions where the model now drops digits, 41 use the new path where the question needs the usual one (the small difference would be negative), about 70 are slips in the small products and sums, and 32 join the digits wrongly. The small steps are only reliable inside the format the model was trained on.
Step practice from extra routes (`decompose --routes`): the usual traces of the 300 hard training questions contain 463 distinct additions and subtractions with a four-digit number; working each question along several routes (factors swapped, subtracting first, rounding the tens up, tens of D first) gives 2,807 that the model itself computes on a route ending on the training label. Adding them as one-line items raises training accuracy to 99.89% and leaves validation and sampled validation at or below the reference, so more steps built from the same questions are memorised and do not transfer.
Mixed rank (`sft --rank-up`): using the rest of the parameter budget (995,328 of 1,000,000) gives a warm start slightly above the rank-7 reference on validation and sampled validation for both seeds, but the difference is within seed noise and is gone after GRPO. The round-5 split warm start alone (4765 and 4760 sampled) already matches the GRPO models, so at this point the traces, not GRPO or adapter size, set the accuracy.
