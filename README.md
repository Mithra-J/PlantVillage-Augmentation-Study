# PlantVillage augmentation failure-replication study

ResNet-18 (from scratch) x 12 augmentation configs x 8 seeds, one fixed stratified split.

## 1. Setup (VS Code terminal)
```
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```
Select the `.venv` interpreter in VS Code (Ctrl+Shift+P -> "Python: Select Interpreter").

## 2. Dataset
Put class folders directly inside `data/PlantVillage/`, e.g.
`data/PlantVillage/Tomato___Late_blight/*.jpg`.
- Full dataset (38 classes, ~54k images): https://data.mendeley.com/datasets/tywbtsjrjv/1
- Kaggle `emmarex/plantdisease` is a smaller 15-class subset; it also works,
  but then report it as a subset in the paper.
An extra wrapper folder (`PlantVillage/PlantVillage/...`) is handled automatically.

## 3. Test the pipeline first (no dataset needed)
```
python make_dummy_data.py
python run_experiments.py --quick
```
Then delete `data/PlantVillage/` and `cache/`, and add the real data.

## 4. Run the study
```
python run_experiments.py              # all 12 configs x 8 seeds (resumable)
python analyze_results.py              # tables + figures in results/
```
Stop with Ctrl+C any time; re-running skips finished runs.
Partial runs: `python run_experiments.py --configs C0_none C1_flip --seeds 0 1 2`

## Speed notes (CPU)
Defaults: 64x64 images, 30 epochs, batch 32. Edit `config.py` to change
`IMG_SIZE`, `EPOCHS`, `NUM_WORKERS`. Time one run first, then multiply by 96.
If the total is too long, reduce `EPOCHS` (apply the same value to every config).

## Outputs (results/)
- `table1_main_results.csv`: mean/sd, delta vs baseline, bootstrap CI, t-test, Holm-adjusted p, TOST equivalence (margin 0.2 pp), Levene variance test
- `kendall_w.txt`, `cost_vs_gain.csv`, `per_class_delta_f1.csv`
- `fig_boxplot_accuracy.png`, `fig_per_class_delta_f1.png`

## Files
config.py | data_utils.py | augmentations.py | run_experiments.py | analyze_results.py | make_dummy_data.py
