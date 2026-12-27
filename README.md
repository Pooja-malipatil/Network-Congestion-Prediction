<div align="center">

# 📡 4G Network Congestion Prediction

### Machine-learning classification of the *cause* of congestion in 4G cells

Tells network teams whether a congested cell has a **radio (RAN)** problem or a **backhaul** problem, from traffic, subscriber and cell data.

<br>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-9_passing-2EA44F?style=for-the-badge)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview) · [Results at a glance](#-results-at-a-glance) · [Dashboard](#-dashboard)
- [Congestion classes](#-congestion-classes) · [Dataset](#-dataset) · [How it works](#%EF%B8%8F-how-it-works)
- [Model performance](#-model-performance) · [Getting started](#-getting-started) · [Using batch prediction](#-using-batch-prediction)
- [Testing](#-testing) · [Project structure](#-project-structure) · [Limitations](#-limitations-and-honest-notes)
- [Troubleshooting](#-troubleshooting) · [Roadmap](#-roadmap) · [Author](#-author)

## 📌 Overview

A congested cell slows the network for every user, but the fix depends on the **cause**: an overloaded radio part of the tower (RAN) or an overloaded link to the core network (3G/4G backhaul). A simple "busy" alert cannot tell these apart, and checking thousands of cells by hand is slow.

This project trains a **supervised classifier** that reads one observation of a cell (application traffic, subscriber count, time, cell settings and RAN vendor) and predicts one of **four congestion classes**. It then makes the result usable through a **Streamlit dashboard** that can explore the data, compare models, predict single examples with an explanation, and score whole CSV files.

**What the project includes**

- A reproducible training script that compares **four models** with a stratified holdout and **5-fold cross-validation**.
- A leakage-aware scikit-learn **Pipeline** (identifier and constant columns removed, vendor one-hot encoded).
- **Permutation feature importance** to show which inputs matter.
- A **four-tab dashboard**: Explore Data, Models and Features, Try It Yourself (with explanation), Batch Prediction.
- **Nine automated tests** covering data loading, errors, saving, prediction, explanation and the dashboard.

## ✨ Results at a glance

| | |
|---|---|
| **Best model** | Gradient Boosting (tuned), selected automatically by 5-fold CV |
| **Validation accuracy** | **80.12%** on a stratified 25% holdout (19,640 rows) |
| **5-fold CV accuracy** | **79.93%** |
| **Improvement over Random Forest** | about **+5.7 points** (74.41% → 80.12%) |
| **Easiest class** | No congestion (F1 ≈ 0.90) |
| **Hardest class** | 4G backhaul (F1 ≈ 0.71), confused with 4G RAN and 3G backhaul |

> These are validation scores on labelled data. The supplied test file has **no labels**, so no test-set accuracy can be reported. See [Limitations](#-limitations-and-honest-notes).

## 🖥️ Dashboard

Start it with `python -m streamlit run app.py`.

| Tab | What you can do |
|---|---|
| 📊 **Explore Data** | See row counts, class and vendor distributions, application traffic statistics, and browse or filter records. |
| ⭐ **Models and Features** | Compare all four models (validation accuracy, macro F1, CV accuracy) and view the top 15 permutation-importance features. |
| 🤖 **Try It Yourself** | Pick an example of any class, edit the 5 most important inputs, see the predicted class and probabilities, and see **which inputs supported the prediction**. |
| 📁 **Batch Prediction** | Upload a CSV (or use the project's test file) and get a predicted class and confidence for every row, with a download button. |

<!-- Add your screenshots to docs/images/ and uncomment:
![Explore Data](docs/images/explore.png)
![Models and Features](docs/images/models.png)
![Try It Yourself](docs/images/try-it.png)
![Batch Prediction](docs/images/batch.png)
-->

## 🧠 Congestion Classes

| Class | Meaning | Typical fix |
|---|---|---|
| `NC` | No congestion | None needed |
| `4G_RAN_CONGESTION` | The radio part of the 4G cell is overloaded | Radio capacity, load balancing |
| `4G_BACKHAUL_CONGESTION` | The 4G link to the core network is overloaded | Backhaul capacity |
| `3G_BACKHAUL_CONGESTION` | The 3G link to the core network is overloaded | 3G backhaul capacity |

## 📊 Dataset

| File | Records | Columns | Description |
|---|---:|---:|---|
| `data/train_upd.csv` | 78,560 | 39 | Labelled data for training and evaluation |
| `data/test_upd.csv` | 26,305 | 38 | Unlabelled data to predict |

- **Target:** `Congestion_Type` (four balanced classes, about 19,300–19,800 rows each).
- **Identifier:** `cell_name` (unique per row, excluded from learning).
- **No missing values** in either file.
- **Inputs used (34 columns):** application traffic (`*_total_bytes`), `subscriber_count`, day / hour / minute, `beam_direction`, `cell_range`, `tilt`, `ran_vendor`.
- **Excluded columns:** `cell_name` (identifier), `par_year`, `par_month`, `4G_rat` (same value in every row, so they carry no information).

## ⚙️ How It Works

```mermaid
flowchart TD
    A["train_upd.csv and test_upd.csv"] --> B["Load data with file checks"]
    B --> C["Remove identifier and constant columns"]
    C --> D["Stratified 75/25 split"]
    D --> E["Pipeline: one-hot encode vendor, scale for Logistic Regression"]
    E --> F1["Logistic Regression"]
    E --> F2["Random Forest"]
    E --> F3["Gradient Boosting (default)"]
    E --> F4["Gradient Boosting (tuned)"]
    F1 --> G["Validation accuracy, macro F1 and 5-fold CV"]
    F2 --> G
    F3 --> G
    F4 --> G
    G --> H["Select best model by CV accuracy"]
    H --> I["Classification report, confusion matrix, permutation importance"]
    I --> J["Refit best model on all labelled rows"]
    J --> K["Save model, predictions, importance and comparison table"]
    K --> L["Streamlit dashboard and tests"]
```

**1. Data preparation.** Load the CSVs (with a clear error if a file is missing), drop `cell_name` and the three constant columns, and separate the target. The vendor name is one-hot encoded **inside the Pipeline**, so training and prediction always use identical transforms.

**2. Model comparison.** Four models are trained on the same stratified split and scored with the same 5-fold cross-validation:

| Model | Why it is included |
|---|---|
| Logistic Regression | Simple, fast baseline (inputs are standardised) |
| Random Forest | Many decision trees voting; the Phase-1 model |
| Gradient Boosting (default) | Trees built one after another, each fixing the previous errors |
| Gradient Boosting (tuned) | Smaller trees (15 leaves), lower learning rate (0.05), 800 iterations, minimum 50 rows per leaf |

**3. Selection and final model.** The model with the best CV accuracy is selected, evaluated in detail, then **refit on all labelled rows** to predict the test file.

**4. Feature importance.** Permutation importance shuffles one input at a time and measures the accuracy drop; a bigger drop means the model relies on that input more.

**5. Explaining one prediction.** For each of the top 10 inputs, the dashboard replaces the value with the typical (median) value and measures how much the probability of the predicted class drops. This is a simple *feature-ablation* explanation, not SHAP: it shows which inputs support the prediction for this one example.

## 📈 Model Performance

Scores from `outputs/model_comparison.csv` (stratified 25% holdout, 19,640 rows, `random_state=42`, and 5-fold CV on all labelled rows):

| Model | Validation accuracy | 5-fold CV accuracy |
|---|---:|---:|
| Logistic Regression | 79.37% | 79.05% |
| Random Forest | 74.41% | 74.30% |
| Gradient Boosting (default) | 79.70% | 79.32% |
| **Gradient Boosting (tuned)** | **80.12%** | **79.93%** |

### Class-wise results (selected model, validation split)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 3G backhaul | 0.78 | 0.80 | 0.79 | 4,922 |
| 4G backhaul | 0.71 | 0.71 | 0.71 | 4,941 |
| 4G RAN | 0.83 | 0.79 | 0.81 | 4,834 |
| No congestion (NC) | 0.89 | 0.91 | 0.90 | 4,943 |
| **Accuracy** | | | **0.80** | 19,640 |

**What the numbers say**

- Switching from Random Forest to boosting is the big gain (about +5 points).
- Tuning adds only about **+0.4 points**. A plain **Logistic Regression reaches 79.4%**, so the data itself seems to limit accuracy to roughly 80%.
- Most mistakes are between **4G backhaul and 4G RAN**; the available inputs do not separate these two well.

## 🚀 Getting Started

**Prerequisites:** Python 3.10+, pip, Git.

```bash
git clone https://github.com/Pooja-malipatil/Network-Congestion-Prediction.git
cd Network-Congestion-Prediction

# create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install --upgrade pip
pip install -r requirements.txt
```

**Train, test, and launch (in this order):**

```bash
python train_model.py              # trains 4 models, saves everything to outputs/ (takes a few minutes)
python tests.py                    # runs the 9 tests
python -m streamlit run app.py     # opens the dashboard
```

Use `python -m streamlit` so the dashboard runs with the same Python (and scikit-learn version) that trained the model.

**Files created in `outputs/`:**

| File | Description |
|---|---|
| `model.joblib` | Saved trained Pipeline |
| `congestion_predictions.csv` | Predictions for the 26,305 test rows |
| `feature_importance.csv` | Permutation importance of each input |
| `model_comparison.csv` | Scores of the four models |
| `validation_report.txt` | Scores, classification report and confusion matrix |

## 📁 Using Batch Prediction

1. Open the **Batch Prediction** tab.
2. Upload a CSV, or tick *Use the project's test file* for a demo.
3. The file needs the same input columns as `test_upd.csv`. `cell_name` is optional and extra columns are ignored.
4. You get `Predicted_Congestion` and `Confidence` for each row, a class-count chart, and a **Download predictions** button.

If a required column is missing, the dashboard lists the missing column names instead of crashing.

## ✅ Testing

`python tests.py` runs nine checks and prints PASS or FAIL for each:

| ID | Test | What it checks |
|---|---|---|
| T1 | Dataset loading | Training CSV loads |
| T2 | Congestion classification | The model predicts all four classes |
| T3 | Dataset validation | A missing file gives a clear error message |
| T4 | Model prediction | A valid row gets one of the four classes |
| T5 | Model saving | `model.joblib` exists, loads, and predictions file is complete |
| T6 | Dashboard prediction | The dashboard runs and shows a prediction |
| T7 | Batch prediction | 500 rows get valid classes and confidence between 0 and 1 |
| T8 | Invalid CSV rejected | A file with a missing column is refused with a clear message |
| T9 | Prediction explanation | Ten inputs are scored for one prediction |

## 📂 Project Structure

```text
Network-Congestion-Prediction/
├── data/
│   ├── train_upd.csv
│   ├── test_upd.csv
│   └── DATASET_SUMMARY.txt
├── notebooks/
│   └── 4G_Network_Congestion_Analysis.ipynb
├── outputs/                      # created by train_model.py
│   ├── model.joblib
│   ├── congestion_predictions.csv
│   ├── feature_importance.csv
│   ├── model_comparison.csv
│   └── validation_report.txt
├── app.py                        # Streamlit dashboard (4 tabs)
├── train_model.py                # model comparison, selection, saving
├── predict_utils.py              # batch prediction and explanation helpers
├── tests.py                      # 9 automated tests
├── requirements.txt
└── README.md
```

## ⚠️ Limitations and Honest Notes

- **No test-set accuracy.** `test_upd.csv` has no labels; all scores are from validation and cross-validation on the labelled file.
- **Slight optimism in the tuned score.** The tuned settings were chosen after looking at the same validation split used for reporting, so the 80.12% may be a little optimistic. The 5-fold CV score (79.93%) is the safer number.
- **Random split, not time-based.** Rows are split randomly, so the result does not prove how the model behaves on future weeks of data.
- **Dashboard examples are training rows.** "Try It Yourself" samples from the training data, so the model has seen them. They demonstrate the tool; they are not independent test cases.
- **Explanations are local and simple.** Feature ablation shows what supports one prediction; it is not a causal explanation.
- **Accuracy ceiling.** A linear model scores almost the same as boosting, which suggests the inputs cannot fully separate 4G backhaul from 4G RAN.

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `OSError: [WinError 1450] Insufficient system resources` | Already handled: training runs with `N_JOBS = 1`. Keep it at 1 on low-memory Windows PCs. |
| Training takes several minutes | Expected: four models with 5-fold CV run one after another. |
| `InconsistentVersionWarning` or the model cannot be loaded | The saved model came from a different scikit-learn version. Run `python train_model.py` again. The dashboard also rebuilds a model automatically if loading fails. |
| `Please replace use_container_width with width` | Already fixed in `app.py`. |
| `ConnectionResetError: [WinError 10054]` in the terminal | Harmless Windows message when a browser tab closes; the app keeps working. |
| Dashboard says outputs are missing | Run `python train_model.py` first. |

## 🔮 Roadmap

- Separate 4G backhaul from 4G RAN better (new features, error analysis on misclassified rows).
- Evaluate on independently labelled data, with a time-based split.
- Add SHAP-based explanations and a prediction history to the dashboard.
- Package the model behind a small API for use by monitoring tools.

## 👩‍💻 Author

**Pooja Malipatil**

- GitHub: [@Pooja-malipatil](https://github.com/Pooja-malipatil)
- Repository: [Network-Congestion-Prediction](https://github.com/Pooja-malipatil/Network-Congestion-Prediction)

---

<div align="center">

**Built with Python, Scikit-learn and Streamlit.**

</div>