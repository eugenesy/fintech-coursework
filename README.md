# FinTech Coursework — NTU EE5183 (Spring 2025)

Coursework for **EE5183: Financial Technology** at National Taiwan University (Spring 2025).

**Author:** [Eugene Sy (施辰穎)](https://homepage.ntu.edu.tw/~d13949006/)

> **Final Project Note:** The course's final project won the **NTU FinTech Outstanding Innovation Award** and later evolved into **GAP-TGN** ([arXiv:2602.05514](https://arxiv.org/abs/2602.05514)).

## Repository Structure

```text
.
├── hw1-credit-card-fraud/
│   ├── hw1_credit_card_fraud.ipynb
│   ├── report.pdf
│   └── assets/
│       ├── aggregated_metrics.csv
│       ├── best_params_experiments.txt
│       └── *.png
├── hw2-stock-prediction/
│   ├── hw2_stock_prediction.ipynb
│   └── report.pdf
└── hw3-graph-neural-networks/
    ├── hw3_gnn_copurchase.ipynb
    ├── report.pdf
    └── assets/
        ├── LinkPrediction_Val_Metrics.png
        └── *.png
```

## Assignments

### HW1 — Credit Card Fraud Detection (`hw1-credit-card-fraud/`)

Classification on an imbalanced credit-card transaction dataset comparing **Logistic Regression**, **Random Forest**, **SVM**, **DNN**, and **XGBoost** across two training setups: the full imbalanced dataset vs. an undersampled balanced subset (plus tuned XGBoost on the full dataset).

- **Notebook:** [`hw1_credit_card_fraud.ipynb`](hw1-credit-card-fraud/hw1_credit_card_fraud.ipynb)
- **Report:** [`report.pdf`](hw1-credit-card-fraud/report.pdf)
- **Saved Metrics & Best Hyperparameters:** [`aggregated_metrics.csv`](hw1-credit-card-fraud/assets/aggregated_metrics.csv), [`best_params_experiments.txt`](hw1-credit-card-fraud/assets/best_params_experiments.txt)

| Setup | Model | Macro F1 | Accuracy | ROC AUC | PRC AUPRC |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Full Data | Logistic Regression | 0.9257 | 0.9992 | 0.9826 | 0.8353 |
| Full Data | Random Forest | 0.9297 | 0.9993 | 0.9862 | 0.8570 |
| Full Data | SVM | 0.8257 | 0.9984 | 0.9244 | 0.6623 |
| Full Data | DNN | 0.9310 | 0.9993 | 0.9832 | 0.8589 |
| Full Data | **XGBoost** | **0.9512** | **0.9995** | **0.9897** | **0.9029** |
| Undersampled | Logistic Regression | 0.5419 | 0.9549 | 0.9779 | 0.7623 |
| Undersampled | Random Forest | 0.5967 | 0.9793 | 0.9804 | 0.8203 |
| Undersampled | SVM | 0.6268 | 0.9856 | 0.9613 | 0.7889 |
| Undersampled | DNN | 0.5564 | 0.9648 | 0.9862 | 0.5751 |

![HW1 ROC and Precision-Recall Curves](hw1-credit-card-fraud/assets/overlapping_curves.png)

### HW2 — Stock Price Prediction (`hw2-stock-prediction/`)

Forecasting Microsoft (`MSFT`) daily stock prices with **Vanilla RNN**, **LSTM**, and **GRU** across three feature sets: **Baseline** historical price features, **Enhanced** technical indicators, and an **Augmented** bonus setup combining the baseline features with daily **FinBERT** news sentiment probabilities.

- **Notebook:** [`hw2_stock_prediction.ipynb`](hw2-stock-prediction/hw2_stock_prediction.ipynb)
- **Report:** [`report.pdf`](hw2-stock-prediction/report.pdf)

| Feature Set | Model | MSE | RMSE | MAE | R² |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Baseline | Vanilla RNN | 0.0054 | 0.0735 | 0.0613 | 0.7578 |
| Baseline | **LSTM** | **0.0017** | **0.0412** | **0.0308** | **0.9239** |
| Baseline | GRU | 0.0049 | 0.0697 | 0.0583 | 0.7822 |
| Enhanced | Vanilla RNN | 0.0050 | 0.0707 | 0.0600 | 0.7760 |
| Enhanced | LSTM | 0.0038 | 0.0619 | 0.0504 | 0.8282 |
| Enhanced | GRU | 0.0049 | 0.0696 | 0.0569 | 0.7825 |
| Augmented (FinBERT) | LSTM | 0.0026 | 0.0510 | 0.0402 | 0.8836 |

### HW3 — Graph Neural Networks on a Co-Purchase Network (`hw3-graph-neural-networks/`)

Transductive node classification and bonus link prediction on a homogeneous co-purchase graph (**13,752 nodes**, **287,209 edges**, **767 node features**, **10 classes**). Compares a tuned **MLP** baseline against **GCN** and **GAT** with grid search, training curves, confusion matrices, and t-SNE embedding visualizations.

- **Notebook:** [`hw3_gnn_copurchase.ipynb`](hw3-graph-neural-networks/hw3_gnn_copurchase.ipynb)
- **Report:** [`report.pdf`](hw3-graph-neural-networks/report.pdf)
- **Plots:** [`assets/`](hw3-graph-neural-networks/assets/)

| Task | Model | Best Config | Metric |
| :--- | :--- | :--- | :--- |
| Node Classification | MLP | lr=0.005, hidden=128, layers=2 | Test Acc **0.8533** |
| Node Classification | GCN | lr=0.005, hidden=32, layers=3 | Test Acc **0.8997** |
| Node Classification | **GAT** | lr=0.01, hidden=16, layers=2 | Test Acc **0.9071** |
| Link Prediction (Bonus) | GNN Link Predictor | Epoch 400 | Val AUC **0.8787**, Val AP **0.8651** |

![HW3 Link Prediction Validation AUC and AP](hw3-graph-neural-networks/assets/LinkPrediction_Val_Metrics.png)

## Datasets (Not Included)

Raw third-party and course-provided datasets are omitted from this repository to avoid redistributing them. To re-run the notebooks, supply the expected files locally:

- **HW1:** Place the course credit-card fraud CSV (`hw1_creditcard_dataset.csv`) at the path configured in the notebook (originally loaded from Google Drive in Colab).
- **HW2:** Place `MSFT.csv` (historical daily OHLCV data for Microsoft) and `MSFT_news.pkl` (daily news articles for the optional FinBERT sentiment bonus section) inside `hw2-stock-prediction/`.
- **HW3:** Place `nodes.csv`, `edges.csv`, and `classes.csv` (the co-purchase graph dataset) in the notebook working directory.
