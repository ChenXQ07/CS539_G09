# final/ — segmentation with a review map (integrated system)

CS/ECE 539 Fall 2026, Group 09. Data: ISPRS Vaihingen (IRRG aerial tiles, six land-cover classes).

The system segments an aerial tile and then tells a human reviewer **where to look first**. A reviewer can only
check part of a map, so the output is the land-cover map plus a set of 256×256 regions, picked under an area
budget, that should contain as many wrongly segmented pixels as possible.

![Pipeline](outputs/p4/pipeline.png)

| Stage | Input | Output, handed to the next stage | Trained by the team |
|---|---|---|---|
| ① UNetFormer segmentation (neural) | image patch, 3×256×256 | class probabilities, 6×256×256; fused over sliding windows into a tile map | yes: ResNet-18 encoder fine-tuned, decoder from scratch |
| ② Error-rate CNN (neural) | image + probabilities of the same patch, 9×256×256 | one number in [0, 1]: predicted share of wrong pixels | yes: ResNet-50 encoder fine-tuned, new head |
| ③ Review-region selection | one score per region of the tile | regions picked from the highest score down until 10% of the tile area is used | no parameters |

Baseline for the comparison: stage ② is replaced by a confidence score read directly from stage ①, the mean of
(1 − max class probability) over the patch. Everything else (segmentation, regions, budget, tiles) is the same.

## Results

Metric of the complete system: **error coverage** = wrong pixels inside the selected regions ÷ wrong pixels in
the tile, at a review budget of 10% of the scored area. All numbers are in [outputs/results.md](outputs/results.md).

| Ranking of the regions | Validation (tiles 3, 32) | Test (tiles 5, 15, 21, 30) |
|---|---|---|
| Confidence ranking (baseline) | 26.8% | **22.3%** |
| Error-CNN ranking, mean of 3 seeds (range) | 12.7% (10.6–14.0%) | 13.1% (12.7–13.5%) |
| True error-rate ranking (oracle reference) | 29.9% | 28.1% |
| Random ranking (expected) | 9.4% | 9.3% |

The learned stage ② beats random selection but not the confidence baseline, on validation and on the held-out
test tiles. Segmentation (stage ①) on the test tiles: UNetFormer mIoU 0.8026, overall accuracy 0.9018
(ResNet-50 U-Net 0.7998, ViT-B/16 FPN 0.7917).

![Coverage on the test tiles](outputs/p4/test/coverage_curve.png)

## Layout

| Path | Contents |
|---|---|
| `P1_split/run.py` | Fixes the tile split, checks the data, cuts the patch grid |
| `P2_segment/train_seg.py` | Trains UNetFormer and the two comparison models on the split |
| `P2_segment/export.py` | Scores the models; exports class and probability maps of UNetFormer |
| `P3_error/patch_table.py` | True error rate and confidence score of every patch |
| `P3_error/train_cnn.py` | Trains the error-rate CNN (3 seeds); with `--test` scores the test tiles with the saved weights |
| `P3_error/ablate_inputs.py` | Analysis: scores the patches with the image or the probabilities removed |
| `P4_review/run.py` | Selects review regions, compares the rankings, draws the maps |
| `P4_review/figures.py`, `flowchart.py`, `report.py` | Report figures, flowchart, `outputs/results.md` |
| `g09_common.py` | Shared paths, tile I/O, patch grid |
| `train.py`, `utils.py`, `model/` | Segmentation training loop, data loading, metrics, the three networks |
| `download_weights.py` | Fetches the trained weights |
| `outputs/` | Saved results of every stage (see below) |

## Setup

Tested with Python 3.14, PyTorch 2.11 (CUDA 12.8) on one NVIDIA RTX 5080 (16 GB), Windows 11. A CUDA GPU is required.

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**Data.** Download the Vaihingen data from the
[ISPRS 2D Semantic Labeling benchmark](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-vaihingen.aspx)
(the data is not included in this repository). Arrange it as

```
<data folder>/Vaihingen/top/top_mosaic_09cm_area<N>.tif
<data folder>/Vaihingen/gts_for_participants/top_mosaic_09cm_area<N>.tif
<data folder>/Vaihingen/gts_eroded_for_participants/top_mosaic_09cm_area<N>_noBoundary.tif
```

and either put it at `final/data/` or point the environment variable `G09_DATA_DIR` at `<data folder>`
(PowerShell: `$env:G09_DATA_DIR = "D:\Data_Lab"`; bash: `export G09_DATA_DIR=/path/to/data`).

**Models.** The trained weights are release assets of this repository
([`final-weights`](https://github.com/ChenXQ07/CS539_G09/releases/tag/final-weights)), because they exceed
the size GitHub accepts in a repository:

```
python download_weights.py          # UNetFormer + three error-rate CNNs, about 330 MB
python download_weights.py --all    # also the ResNet and ViT comparison models, about 505 MB more
```

The script places each file and checks its SHA-256 sum. The ImageNet-pretrained encoders used for training are
downloaded by `timm` on first use.

## Run

Run every command from this folder (`final/`).

See [REPRODUCIBILITY_NOTES.md](REPRODUCIBILITY_NOTES.md) for verification scope and interpretation of the oracle reference.

**A. Reproduce the reported numbers from the saved weights (about 5 minutes).** Every file this writes is already
in `outputs/`; a rerun on our machine reproduced all of them exactly.

```
python -m P1_split.run                  # split, data check, patch grid
python -m P2_segment.export             # development tiles: scores, class and probability maps
python -m P3_error.patch_table          # true error rate and confidence score per patch
python -m P4_review.run                 # validation: coverage table, review maps
python -m P2_segment.export --test      # the same four steps on the held-out test tiles
python -m P3_error.patch_table --test
python -m P3_error.train_cnn --test     # scores the test patches with the saved CNNs, no training
python -m P4_review.run --test
python -m P3_error.ablate_inputs        # optional analysis (add --test for the test tiles)
python -m P4_review.flowchart
python -m P4_review.figures
python -m P4_review.report              # writes outputs/results.md
```

`export` skips a comparison model whose weights are absent. `P4_review.run` (validation) reads the saved
validation scores `outputs/p3/cnn_scores_seed*.csv`.

**B. Retrain from scratch.** After `P1_split.run`:

```
python -m P2_segment.train_seg          # UNetFormer about 30 min, ResNet 1.5-2 h, ViT about 3 h
python -m P2_segment.export
python -m P3_error.patch_table
python -m P3_error.train_cnn            # 3 seeds + one check inside the training tiles, about 35 min
```

then continue with `P4_review.run` and the `--test` commands of A. Seeds are fixed (segmentation 0; CNN 0, 1, 2),
but GPU training is not bit-reproducible, so retrained numbers can differ slightly from the saved ones.

## Data split and evaluation protocol

The 16 labelled tiles are split by tile before any patch is cut (`outputs/p1/split.json`, shuffle seed 0):

| Use | Tiles |
|---|---|
| Segmentation training | 1, 7, 11, 13, 23, 26, 34, 37 |
| Error-rate CNN training (never seen by the segmentation model) | 17, 28 |
| Validation: checkpoint selection and all development comparisons | 3, 32 |
| Test: held out, scored once after every setting was frozen | 5, 15, 21, 30 |

The CNN trains on tiles the segmentation model has not seen, so its targets are the errors that model makes on
new imagery. Test-phase scripts write separate `*_test` files and do not touch the development files.
`outputs/final_test.log` is the log of the single test run.

## Saved results

| Path | Contents |
|---|---|
| `outputs/results.md` | Every reported table |
| `outputs/p1/` | Split, patch grid, data-check report |
| `outputs/p2/log/`, `outputs/p2/weights/*_history.json`, `summary.csv` | Training logs (loss every 100 iterations, validation after every epoch), validation history, run summary |
| `outputs/p2/metrics_<model>[_test].json` | Per-class IoU, mIoU, OA per subset and tile; test files include the confusion matrix |
| `outputs/p2/export/UNetformer/` | Predicted class maps of the 8 exported tiles (probability maps are regenerated by `export`) |
| `outputs/p3/patches_UNetformer[_test].csv` | Per-patch true error rate and confidence score |
| `outputs/p3/cnn_metrics_*.json`, `cnn_scores_*.csv`, `train_cnn_seed*.out` | CNN training history, scores per patch, metrics |
| `outputs/p3/input_ablation[_test].json` | Input-ablation analysis |
| `outputs/p4/val/`, `outputs/p4/test/` | Coverage tables, coverage curves, review maps and comparison figures per tile |
| `outputs/p4/` | Flowchart, training curves, traced example, score scatter, error analysis |

## Limitations

- One dataset and one city; 2 validation and 4 test tiles, so per-tile coverage varies widely (13.8% to 38.4% for the baseline on test).
- The error-rate CNN has only two training tiles (148 patches of area). Its predictions stay below about 0.33 while true patch error rates exceed 0.8.
- The confidence score averages over scored pixels, which uses the boundary mask of the ground truth; averaging over all pixels gives 20.1% instead of 22.3% on test.
- An earlier exploratory run (see `Stage1_results/` in the repository root) trained on 12 tiles and selected checkpoints on tiles 5, 15, 21, 30. Those weights are not used here; all models in `final/` were retrained on the split above.

## Acknowledgements and references

- `train.py` and `utils.py` are adapted from the supplied RSSS_code implementation, which follows the code release of
  Ma et al., *RS3Mamba* (IEEE GRSL, 2024), https://github.com/sstary/SSRS.
- `model/UNetFormer.py`: Wang et al., *UNetFormer: A UNet-like transformer for efficient semantic segmentation of remote sensing
  urban scene imagery*, ISPRS J. Photogramm. Remote Sens. 190 (2022), https://github.com/WangLibo1995/GeoSeg.
- Pretrained encoders: Wightman, *PyTorch Image Models (timm)*, https://github.com/huggingface/pytorch-image-models.
- Data: ISPRS 2D Semantic Labeling Contest, Vaihingen.
- Confidence baseline: Hendrycks and Gimpel, *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks*, ICLR 2017.
