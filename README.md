# hackeggs

Ollama/Qwen2.5-VL-7B baseline for the Kaggle boxing action recognition challenge.

The pipeline is intentionally simple:

1. read Kaggle `train.csv`, `test.csv`, and `sample_submission.csv`;
2. sample frames from each video;
3. ask local Ollama model `qwen2.5vl:7b` to choose one class from a closed label list;
4. parse JSON answers;
5. build `submission.csv` in the same shape as `sample_submission.csv`.

## Setup

```bash
cd ~/PycharmProjects/hackeggs
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Install Ollama separately, then pull the model:

```bash
./scripts/start_ollama.sh
```

## Expected Data Layout

Put competition files under `data/`:

```text
data/
  train.csv
  test.csv
  sample_submission.csv
  train/...
  test/...
```

If class names cannot be inferred from `train.csv`, put one label per line into:

```text
configs/classes.txt
```

## Predict

```bash
hackeggs-predict \
  --data-dir data \
  --output outputs/submission.csv \
  --predictions-jsonl outputs/ollama_predictions.jsonl \
  --model qwen2.5vl:7b \
  --num-frames 12
```

Useful flags:

```bash
--limit 20              # smoke test on a few videos
--ollama-url http://localhost:11434
--temperature 0.0
--num-predict 128
```

## Deploy Locally

This prepares the venv, installs the package, starts Ollama, pulls the model, and runs prediction if `data/` is ready:

```bash
./scripts/deploy_local.sh
```

Override defaults with environment variables:

```bash
OLLAMA_MODEL=qwen2.5vl:7b NUM_FRAMES=8 LIMIT=20 ./scripts/deploy_local.sh
```

## Local Validation

If `train.csv` has labels, predict a small train slice first:

```bash
hackeggs-predict \
  --data-dir data \
  --split train \
  --limit 50 \
  --predictions-jsonl outputs/ollama_train_predictions.jsonl
```

Then create a validation report:

```bash
hackeggs-eval \
  --data-dir data \
  --predictions-jsonl outputs/ollama_train_predictions.jsonl
```

## Notes

This is a zero-shot / weak-supervision baseline. For leaderboard work, use this output as:

- a quick baseline submission;
- pseudo-labels for test-time analysis;
- a teacher signal for a smaller VideoMAE or Timesformer classifier.
