# Experiments (benchmark runs)

This folder contains utilities to **run repeated evaluations** and save:

- Average **accuracy** (mAP@0.5 and mAP@0.5:0.95)
- Average **runtime** (inference/NMS/total in ms per image)
- Plots (PNG) + raw results (CSV/JSON)

## Run

Example (3 repeats):

```bash
python experiments/run_benchmark.py ^
  --data data/cbc.yaml ^
  --weights runs/train/exp/weights/best.pt ^
  --task val ^
  --img-size 640 ^
  --batch-size 32 ^
  --device 0 ^
  --runs 3
```

Outputs are saved under `experiments/runs/<timestamp>_.../`.

