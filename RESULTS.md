# Results

All numbers below come from runs on 2 December 2026. Anything that was not run, or ran but is not trustworthy, is marked as such.

Hardware: training and P2 on a Windows PC (NVIDIA GTX 1650, torch 2.14.1+cu126). Deployment and P3 on a Jetson Orin Nano developer kit (MAXN_SUPER, CPU and GPU min clock equal to max clock, TensorRT 10.3).

## Resume placeholders

| Placeholder | Value |
|---|---|
| P1 test accuracy | **94.9 %** |
| P1 macro-F1 | **0.905** |
| P1 labeled wafer count | **173 k** (172,950) |
| P1 Jetson latency | **0.183 ms** per wafer (FP16, batch 1) |
| P1 throughput | **5,832 wafers/s** |
| P1 energy | **2.07 mJ** per wafer (whole board, idle power included) |
| P2 sensors kept | **325 of 591** |
| P2 ROC-AUC | **0.542** (random forest, time-ordered split; close to chance) |
| P2 fail recall at 10 % false-alarm rate | **7.7 %** |
| P2 SPC-flagged fail lots | **26 of 26**, but the charts also flagged 442 of 445 pass lots, so this shows no discrimination |
| P3 detection delay, per fault and chart | **not valid** (load fault), **not run** (drift, fan) |
| P3 false alarms per hour | **not usable** (see P3) |

## P1: wafer-map defect classifier

| Metric | Value |
|---|---|
| Labeled wafers in WM-811K | 172,950 |
| Wafers used ("none" subsampled to 20,000) | train 31,861 / val 6,827 / test 6,831 |
| Model parameters | 584,041 |
| Epochs | 15 (best checkpoint by validation macro-F1) |
| Test accuracy (PyTorch) | 0.9492 |
| Test macro-F1 | 0.9049 |
| Test accuracy (ONNX Runtime, on the PC) | 0.9492 |
| Test accuracy of the FP16 TensorRT engine | not run |
| INT8 engine (stretch goal) | not run |

Because the "none" class was subsampled, the test mix is not the natural class mix of WM-811K, and accuracy depends on that mix.

| Class | Test recall |
|---|---|
| none | 0.974 |
| Center | 0.967 |
| Donut | 0.917 |
| Edge-Loc | 0.901 |
| Edge-Ring | 0.977 |
| Loc (weakest) | 0.816 |
| Near-full (only 23 test wafers) | 0.957 |
| Random | 0.923 |
| Scratch | 0.894 |

### Jetson Orin Nano, FP16 TensorRT, input 1x3x64x64, 30 s runs

| Metric | `trtexec` alone | `trtexec` under `jpower` (10 ms) |
|---|---|---|
| Mean latency | 0.183 ms | 0.180 ms |
| Median latency | 0.184 ms | 0.180 ms |
| 99th percentile latency | 0.188 ms | 0.185 ms |
| Throughput | 5,831.52 wafers/s | 5,948.51 wafers/s |
| Wafers processed | | 178,459 |
| VDD_IN energy / average power | | 369.79 J / 12.09 W |
| VDD_CPU_GPU_CV energy / average power | | 174.56 J / 5.71 W |
| VDD_SOC energy / average power | | 82.18 J / 2.69 W |
| Energy per wafer (VDD_IN / wafers) | | **2.07 mJ** |

The sampler window (30.58 s) is slightly longer than the timed inference window (30.00 s), so the energy figure includes engine load time. Earlier measurements taken while another benchmark was running on the board were discarded.

## P2: SECOM yield prediction and SPC

| Metric | Value |
|---|---|
| Lots / fail rate | 1,567 / 6.64 % |
| Train / test lots (time-ordered) | 1,096 / 471 (26 test fails) |
| Sensors kept after cleaning | 325 of 591 |

| Model | ROC-AUC | PR-AUC | Fail recall at 10 % FAR | Balanced accuracy at 0.5 |
|---|---|---|---|---|
| Logistic regression | 0.482 | 0.055 | 3.8 % | 0.496 |
| Random forest | 0.542 | 0.062 | 7.7 % | 0.500 |
| Gradient boosting | 0.536 | 0.061 | 7.7 % | 0.504 |

None of the models predicts failures on later lots in a useful way. SECOM is known to be hard.

SPC on the top 10 sensors (Western Electric rules, limits from training pass lots):

| Metric | Value |
|---|---|
| Test lots flagged by any chart | 468 of 471 |
| Fail lots flagged | 26 of 26 |
| Pass lots flagged | 442 of 445 |

Per-sensor counts are in `results/report.json`.

![Sensor s040](figures/p2_spc_s040.png)
![Sensor s033](figures/p2_spc_s033.png)

## P3: SPC tool-health monitor (VDD_IN power, 1 s subgroups)

**Outcome: the detectors are not valid on this signal.** Every variant tried alarms on fault-free data, so no detection delay can be claimed.

### Original method (moving-range sigma, limits from healthy run 1)

Limits: mean 12,068 mW, sigma 22.0 mW.

| | Shewhart + WE | EWMA | CUSUM |
|---|---|---|---|
| Healthy run 2: false alarms (of 172 one-second subgroups) | 172 | 171 | 172 |
| Same, expressed per hour | 3,600 | 3,579 | 3,600 |
| Load fault: alarms before injection (of 80) | 80 | 79 | 79 |
| Load fault: detection delay | not valid | not valid | not valid |

### Limits refitted on the first 80 s of each run (moving-range sigma / overall std)

| | Shewhart + WE | EWMA | CUSUM |
|---|---|---|---|
| Healthy run 1, false-alarm rate at 80-180 s | 99 % / 98 % | 99 % / 97 % | 99 % / 97 % |
| Healthy run 2, false-alarm rate at 80-180 s | 93 % / 62 % | 75 % / 2 % | 94 % / 2 % |
| Load fault: alarms before injection (of 80) | 80 / 59 | 76 / 7 | 79 / 20 |
| Load fault: detection delay | not valid | not valid | not valid |

| Fault | Status |
|---|---|
| Step load (second `trtexec`, injected at 90.02 s; used because `stress-ng` was not installed) | run, delays not valid |
| Governor drift | not run: the method was already failing on healthy data |
| Fan off | not run: same reason |

### What the data shows

- Within a run the power rail is very steady from second to second, but it drifts by tens of mW, and the level differs between launches (about 12.10 W and 12.30 W for the two healthy runs). Limits built from short-term noise are far too tight for that.
- The load step is visible by eye: power fell from about 12.14 W to 11.95 W at 90 s. The charts cannot credit it because they were already alarming.
- A first round of P3 runs was discarded: another benchmark was running on the board at the same time.

![Load fault run, limits from the first 80 s](figures/p3_load_fault.png)

## Changes made to the code during the runs

- `p1-wafer-defect/train.py`: keeps wafer maps as uint8 and one-hot encodes per batch. The original float32 copy of the whole dataset ran out of host RAM in epoch 6.
- ONNX export needed the `onnxscript` package. The training run finished before it was installed, so the export (and `calib_1k.npy`) was produced from `best.pt` by a one-off script that repeats the export code in `train.py`.
- `prep.py` was run unchanged in a separate environment with `pandas<2` and `numpy<2` to read the old pickle.
- `p3-spc-tool-health/spc_monitor.py`: added `fit --sigma std` and `fit --tmax` (the original method stays the default); `score` now skips the 10 s start-up ramp as `fit` does; detection delay is measured to the end of the alarming subgroup.
- `p3-spc-tool-health/fault_run.sh`: new helper that injects a fault at 90 s and records the time. The committed copy takes the sampler path from `$JPOWER`; the run used a hard-coded path.
