# RetCLIP Diabetic Retinopathy Detection

Simple training, inference, and evaluation scripts for fine-tuning and using the RetCLIP vision model on diabetic retinopathy datasets.

## Environment
- Python 3.9+ recommended
- Install dependencies:
  ```
  python -m venv .venv
  .venv\Scripts\activate  # Windows
  pip install -r requirements.txt
  ```

## Data Layout
The loaders expect either of these layouts under `--data_root`:
- New: `train/0..4`, `val/0..4`, `test/0..4`
- Legacy: `sorted_train/0..4`, `sorted_val/0..4`, `sorted_test/0..4`

## Training
Trains RetCLIP with optional class weighting and focal loss. Creates a new run directory under `outputs/retclip_train_*` with configs, checkpoints, and logs.
```
python train.py ^
  --data_root path\to\dataset ^
  --pretrained_path ret-clip.pt ^
  --batch_size 32 ^
  --epochs 50 ^
  --learning_rate 1e-4 ^
  --device cuda
```
Common flags:
- `--use_class_weights` (auto-compute from train split)
- `--loss_type focal --focal_gamma 2.0`
- `--unfreeze_encoder` (fine-tune backbone)
- `--early_stopping_patience 10`

## Inference
Predict on a single image, a directory, or a class directory.
```
python inference.py ^
  --checkpoint outputs\retclip_train_7\best_model.pt ^
  --image path\to\image.jpg ^
  --device cuda
```
Other entry points:
- Directory: `--directory path\to\images`
- Class dir (computes accuracy for that class): `--class_dir path\to\dataset\test\3`
- Save JSON: `--output predictions.json`

## Evaluate Test Dataset
Runs full-set evaluation with confusion matrices and metric plots saved to an output folder.
```
python evaluate_test_dataset.py ^
  --model outputs\retclip_train_7\best_model.pt ^
  --dataset path\to\dataset\test ^
  --output 6_eval_test_dataset ^
  --device cuda
```
If your dataset root already contains `0..4`, pass that root; otherwise pass the `test` subfolder. Results are saved as `confusion_matrix.png`, `normalized_confusion_matrix.png`, and `evaluation_metrics.png`.

## Notes
- The pretrained backbone weights file `ret-clip.pt` should exist at the repo root (or point `--pretrained_path` elsewhere).
- Checkpoints and logs are created automatically; the best model is stored as `best_model.pt` in each run directory.

