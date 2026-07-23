# Neural Network Architectures — Classification & Time-Series Forecasting

A comparative study of five neural network architectures — **MLP, CNN, LSTM,
GRU, and Transformer** — applied to two distinct problems: multiclass
classification and time-series regression. Built for the Connectionist
Systems for Machine Learning course (Data Science, University of Minho).

## Tasks

**Task A — Solar energy injection classification.** Predicts the class of
solar energy injected into the electrical grid (`None`, `Low`, `Medium`,
`High`, `Very_High`) from hourly energy and weather data (2021-2023 for
training, 2023 for test). A multiclass classification problem relevant to
grid planning and renewable energy management.

**Task B — Air quality regression.** Predicts PM2.5 concentration at the
Aotizhongxin station, using the Beijing Multi-Site Air Quality dataset —
hourly meteorological and temporal variables. A time-series regression
problem.

## Approach

- **Data cleaning**: null handling (target-aware, e.g. missing injection
  treated as `None`), removal of redundant/constant columns, IQR-based
  outlier removal for PM2.5.
- **Feature engineering**: one-hot encoding for categorical weather
  descriptions, cyclical (sin/cos) encoding of hour/day/month and wind
  direction to avoid artificial discontinuities (23h → 0h), feature
  selection via Random Forest importance and correlation analysis.
- **Five architectures per task**, sharing the same preprocessing pipeline:
  MLP, 1D-CNN, LSTM, GRU, and a Transformer encoder built from scratch in
  Keras (input embedding, sinusoidal positional encoding, multi-head
  self-attention, feed-forward blocks).
- **Hyperparameter tuning** via Keras Tuner (Hyperband) for every
  architecture — layer count, units, dropout, learning rate, and
  architecture-specific parameters (kernel size, attention heads, `d_model`).

## Results

| | Metric | MLP | CNN | LSTM | GRU | Transformer |
|---|---|---|---|---|---|---|
| Task A | Accuracy | **0.887** | 0.883 | 0.880 | 0.884 | 0.883 |
| | Training time | 1h04m | 21m | 1h14m | 1h22m | 5h59m |
| Task B | RMSE | **19.71** | 21.72 | 21.95 | 21.98 | 46.06 |
| | MAE | **13.46** | 14.41 | 14.64 | 15.14 | 33.40 |
| | Training time | 27m | 50m | 1h49m | 2h36m | 10h49m |

**Key finding**: the simplest architecture (MLP) matched or outperformed the
sequential and attention-based models on both tasks, at a fraction of the
training cost. The Transformer in particular underperformed on Task B,
consistent with attention-based models needing more data than was available
here to learn useful temporal structure. The result underscores that model
complexity should be chosen to match data volume and problem structure,
not assumed from architecture novelty.

## Structure

```
dataset_creation.ipynb        Task A: joining energy + weather tables into train/test sets
task_a_classification.ipynb   Task A: cleaning, feature engineering, all 5 architectures + tuning
task_b_regression.ipynb       Task B: cleaning, feature engineering, all 5 architectures + tuning
data/air_quality_beijing.csv  Beijing Multi-Site Air Quality dataset (Aotizhongxin station)
report.pdf                    Full written report (data description, methodology, results)
```

## Stack

Python · TensorFlow / Keras · Keras Tuner · scikit-learn · pandas ·
imbalanced-learn (SMOTE) · Google Colab

## Notes

- Developed and run on Google Colab; notebooks mount Google Drive
  (`/content/drive/...`) for data access — adjust paths to run locally or
  in another environment.
- Task A's energy dataset is not included here (only the derived, already
  joined dataset used for Task B is); `dataset_creation.ipynb` documents
  the exact joins and cleaning applied to produce it.
