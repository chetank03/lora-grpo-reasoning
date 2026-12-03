# Deep Learning Project 2 — Fall 2026

## Colab
Open `baseline_fall26.ipynb` in Google Colab, select Runtime > Change runtime type > GPU, and run all cells. Upload `mp2_fall26_student.zip` when prompted. The notebook installs pinned libraries in the current runtime, runs the scripts in a clean subprocess, evaluates the base model, trains a GRPO adapter, evaluates it, and creates `submission.csv`. It also downloads an archive of the run (adapter, logs, predictions, and traces). The GPU runtime must have a CUDA-enabled PyTorch installation. No API key or vLLM is required; internet is needed for pip and model downloads. On V100/T4 use FP16 and on A100 use BF16. If PyTorch does not support your GPU, use a compatible CUDA 12.x build (e.g., PyTorch 2.7.1 cu126 on Python 3.9–3.13 in an appropriate environment).

## Local GPU / NYU HPC
Unzip the package and run in its directory, using a single CUDA GPU.

```bash
python -m pip install -r requirements.txt
python reward.py
python baseline.py predict --data validation.csv --output base_validation.csv
python baseline.py train --steps 5 --output smoke
python baseline.py train --steps 150 --output run
python baseline.py predict --adapter run/adapter --data validation.csv --output grpo_validation.csv
python baseline.py predict --adapter run/adapter --data test.csv --output submission.csv
```

The smoke run is optional and is not the final run. Each training run starts from the original base model. The 150-step baseline uses 8 completions per optimizer step (two groups of four); it samples 300 training prompts in one pass, not all 1,800. Increase steps as compute permits. The model uses a fixed prompt and parser, greedy decoding, and a maximum of 64 new tokens. Report all experiments, peak allocated GPU memory, and elapsed time. No accuracy or runtime is guaranteed; the scripts are starter code, not a tuned solution.

## Data
- `train.csv`: 1,800 labeled rows (the only permitted training data)
- `validation.csv`: 300 labeled rows (evaluation / hyperparameter selection only)
- `test.csv`: 600 unlabeled rows
- `sample_submission.csv`: format only; sentinel `-999999` is an invalid answer

Upload only the generated `submission.csv` to Kaggle. Retain the adapter, inference code, and logs for reproducibility. Do not use any arithmetic solver to generate leaderboard predictions.
