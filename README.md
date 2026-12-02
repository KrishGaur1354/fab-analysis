# Fab analytics projects

Three small semiconductor-manufacturing analytics projects. Measured numbers, including what did not work, are in [RESULTS.md](RESULTS.md).

| Project | What it does | Headline result |
|---|---|---|
| P1 `p1-wafer-defect/` | 9-class wafer-map defect CNN, deployed on a Jetson Orin Nano with TensorRT | 94.9 % test accuracy, 0.905 macro-F1, 0.183 ms and 2.07 mJ per wafer |
| P2 `p2-secom-yield/` | Yield-failure prediction and SPC charts on production sensor data | ROC-AUC 0.54 on a time-ordered split: close to chance |
| P3 `p3-spc-tool-health/` | Shewhart, EWMA and CUSUM monitoring of the Jetson's power rail | Negative result: the charts false-alarm on healthy runs |

## Graphs

### P1: wafer-map defect classifier

![Validation accuracy and macro-F1 by epoch](figures/p1_training.png)
![Test recall by defect class](figures/p1_recall.png)
![Test confusion matrix](figures/p1_confusion.png)

### P2: SECOM yield prediction and SPC

![Model ROC-AUC and fail recall compared with chance](figures/p2_models.png)
![Share of fail and pass lots flagged by each SPC chart](figures/p2_spc_rates.png)
![Control chart for sensor s040](figures/p2_spc_s040.png)

### P3: tool-health monitor

Jetson power during the step-load run. The step at 90 s is visible, but the charts were already alarming before it, so no detection delay is claimed.

![Step-load fault run](figures/p3_load_fault.png)

To redraw the P1 and P2 summary graphs: `python tools/make_figures.py`.

A written report is in [report/report.tex](report/report.tex).

## Datasets and credit

- **WM-811K** wafer maps, from M.-J. Wu, J.-S. R. Jang and J.-L. Chen, "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets", IEEE Transactions on Semiconductor Manufacturing, 2015. Downloaded from the Kaggle mirror [qingyi/wm811k-wafer-map](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map).
- **SECOM**, M. McCann and A. Johnston, [UCI Machine Learning Repository, dataset 179](https://archive.ics.uci.edu/dataset/179/secom).

No data or model weights are included in this repository.

## Setup

```
python -m venv .venv
# activate it, then:
pip install numpy pandas scikit-learn matplotlib onnx onnxruntime onnxscript kaggle six
pip install torch --index-url https://download.pytorch.org/whl/cu126   # CUDA PC; use the JetPack wheel on a Jetson
```

## P1: wafer-map defect classifier

You need a Kaggle API token set up for the `kaggle` CLI.

```
kaggle datasets download -d qingyi/wm811k-wafer-map -p data --unzip
```

`LSWMD.pkl` was pickled with an old pandas, so run the prep step in a separate environment with `pip install "pandas<2" "numpy<2"`:

```
python p1-wafer-defect/prep.py --pkl data/LSWMD.pkl --out data/wm811k_64.npz
```

Then, in the main environment:

```
python p1-wafer-defect/train.py --npz data/wm811k_64.npz --epochs 15 --out runs/cnn
python p1-wafer-defect/eval_onnx.py --onnx runs/cnn/model.onnx --npz data/wm811k_64.npz
```

Copy `model.onnx` and `model.onnx.data` to the Jetson, then:

```
/usr/src/tensorrt/bin/trtexec --onnx=model.onnx --fp16 --saveEngine=wafer_fp16.engine --shapes=wafer:1x3x64x64
/usr/src/tensorrt/bin/trtexec --loadEngine=wafer_fp16.engine --shapes=wafer:1x3x64x64 --duration=30
jpower -i 10 -s wafer.json -- /usr/src/tensorrt/bin/trtexec --loadEngine=wafer_fp16.engine --shapes=wafer:1x3x64x64 --duration=30
```

`jpower` is a separate power sampler for the Jetson's rails and is not part of this repository. Energy per wafer is VDD_IN energy divided by the number of queries `trtexec` reports for the same run. Make sure nothing else is running on the board.

## P2: SECOM yield prediction and SPC

Put `secom.data` and `secom_labels.data` in `data/`, then:

```
python p2-secom-yield/secom_yield.py --data data/secom.data --labels data/secom_labels.data --out results/
```

`make_fake_secom.py` writes stand-in files in the same format for testing the script.

## P3: SPC tool-health monitor (Jetson)

```
jpower -i 10 -o healthy.csv  -- /usr/src/tensorrt/bin/trtexec --loadEngine=wafer_fp16.engine --shapes=wafer:1x3x64x64 --duration=180
jpower -i 10 -o healthy2.csv -- /usr/src/tensorrt/bin/trtexec --loadEngine=wafer_fp16.engine --shapes=wafer:1x3x64x64 --duration=180
python3 p3-spc-tool-health/spc_monitor.py fit   --csv healthy.csv --col VDD_IN_mW --limits lim.json
python3 p3-spc-tool-health/spc_monitor.py score --csv healthy2.csv --limits lim.json
```

Fault runs: `p3-spc-tool-health/fault_run.sh <name> <load|drift|fan>`, run from the repository's copy with the engine in `~/tsmc` and `JPOWER` pointing at the sampler. `drift` and `fan` need `sudo -v` first. Only the `load` fault was run. Score with `--fault_t` set to the recorded injection time minus the first timestamp in the CSV.

To fit limits on the pre-fault part of a run, add `--tmax 80` to `fit`; `--sigma std` uses the overall standard deviation instead of the moving range.
