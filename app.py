"""4G Network Congestion Dashboard.

Four tabs:
1. Explore Data        - look at the dataset
2. Models and Features - model comparison and important features
3. Try It Yourself     - predict one example and see what influenced it
4. Batch Prediction    - upload a CSV, get predictions for many cells
"""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from predict_utils import predict_batch, explain_prediction

ROOT = Path(__file__).resolve().parent
TRAIN_PATH = ROOT / "data" / "train_upd.csv"
TEST_PATH = ROOT / "data" / "test_upd.csv"
MODEL_PATH = ROOT / "outputs" / "model.joblib"
IMPORTANCE_PATH = ROOT / "outputs" / "feature_importance.csv"
COMPARISON_PATH = ROOT / "outputs" / "model_comparison.csv"
TARGET = "Congestion_Type"

st.set_page_config(page_title="4G Network Congestion Dashboard", layout="wide")
st.title("4G Network Congestion Analysis")
st.caption("Explore the data, compare models, and predict the congestion type of 4G cells.")

if not TRAIN_PATH.exists():
    st.error("Training data not found. Keep data/train_upd.csv inside the project folder.")
    st.stop()


@st.cache_data
def load_data():
    return pd.read_csv(TRAIN_PATH)


@st.cache_resource(show_spinner="Preparing the model (about 30 seconds, first time only)...")
def load_model():
    """Load the saved model. If it is missing or was saved by a different
    scikit-learn version, train a fresh one here so the dashboard still works."""
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        from train_model import make_pipeline, get_models, FALLBACK_MODEL, IDENTIFIER, USELESS_COLUMNS
        data = load_data()
        X = data.drop(columns=[TARGET, IDENTIFIER] + USELESS_COLUMNS, errors="ignore")
        y = data[TARGET].astype(str)
        model, scale = get_models()[FALLBACK_MODEL]
        return make_pipeline(model, X, scale).fit(X, y)


df = load_data()
tab1, tab2, tab3, tab4 = st.tabs(["📊 Explore Data", "⭐ Models and Features",
                                  "🤖 Try It Yourself", "📁 Batch Prediction"])

# ---------------------------------------------------------------- Tab 1
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows (observations)", f"{len(df):,}")
    c2.metric("Input columns", str(df.shape[1] - 1))
    c3.metric("Congestion types", str(df[TARGET].nunique()))

    st.subheader("How many rows of each congestion type?")
    st.bar_chart(df[TARGET].value_counts())

    st.subheader("Rows by vendor (tower company)")
    st.bar_chart(df["ran_vendor"].value_counts())

    traffic_cols = [c for c in df.columns if c.endswith("_total_bytes")]
    st.subheader("Application traffic")
    selected = st.selectbox("Choose an application", traffic_cols)
    st.write(df[selected].describe().to_frame("Statistics"))

    st.subheader("Browse the records")
    pick = st.selectbox("Filter by congestion type", ["All"] + sorted(df[TARGET].unique()))
    view = df if pick == "All" else df[df[TARGET] == pick]
    st.dataframe(view.head(1000), width="stretch")
    st.caption("Showing at most 1,000 rows.")

# ---------------------------------------------------------------- Tab 2
with tab2:
    st.subheader("Model comparison")
    if COMPARISON_PATH.exists():
        comp = pd.read_csv(COMPARISON_PATH).set_index("model")
        st.dataframe(comp, width="stretch")
        st.bar_chart(comp["cv_accuracy"])
        st.caption("cv_accuracy = average accuracy in 5-fold cross-validation.")
    else:
        st.info("Run `python train_model.py` first to create the comparison.")

    st.subheader("Which inputs matter most to the model?")
    st.write("We shuffled each column one at a time and checked how much the accuracy dropped. "
             "A bigger drop means the model depends more on that column.")
    if IMPORTANCE_PATH.exists():
        imp = pd.read_csv(IMPORTANCE_PATH).head(15).set_index("feature")
        st.bar_chart(imp["importance"])
        st.caption("Top 15 columns. Many applications matter about equally, so no single one decides the answer.")
    else:
        st.info("Run `python train_model.py` first to create this chart.")

# ---------------------------------------------------------------- Tab 3
with tab3:
    st.subheader("Let the model predict the congestion type")
    model = load_model()
    columns = list(model.feature_names_in_)

    st.write("1. Pick a type of example.  2. Change the values if you like.  3. See the prediction and why.")
    left, right = st.columns([1, 1])
    with left:
        cls = st.selectbox("Start from an example of", sorted(df[TARGET].unique()))
        if "seed" not in st.session_state:
            st.session_state.seed = 0
        if st.button("Pick another example"):
            st.session_state.seed += 1
    seed = st.session_state.seed

    example = df[df[TARGET] == cls].sample(1, random_state=seed).iloc[0]
    row = example[columns].to_frame().T.infer_objects()

    ranked = []
    if IMPORTANCE_PATH.exists():
        ranked = [f for f in pd.read_csv(IMPORTANCE_PATH)["feature"] if f in columns]
    top = ranked[:5]

    with left:
        if top:
            st.write("**Change the 5 most important inputs:**")
        for feat in top:
            value = st.number_input(feat, min_value=0, value=int(example[feat]),
                                    key=f"{cls}_{seed}_{feat}")
            row[feat] = value

    prediction = model.predict(row)[0]
    probs = pd.Series(model.predict_proba(row)[0],
                      index=model.named_steps["model"].classes_, name="Probability")

    with right:
        st.metric("Model prediction", prediction)
        st.write("**How sure is the model?**")
        st.bar_chart(probs)
        if prediction == example[TARGET]:
            st.success(f"The real answer for this example is {example[TARGET]}.")
        else:
            st.warning(f"The real answer for this example was {example[TARGET]}.")
        st.caption("These examples come from the training data, so the model has seen them before. "
                   "Real accuracy on new data is about 80%.")

    if ranked:
        st.subheader("What influenced this prediction?")
        numeric_medians = df[ranked[:10]].median()
        label, effects = explain_prediction(model, row, ranked[:10], numeric_medians)
        st.bar_chart(effects.rename("Support for the prediction"))
        st.caption(f"For each input we replaced its value with a typical (median) value and measured how much "
                   f"the probability of '{label}' dropped. A bar to the right means the input supports "
                   f"this prediction; a bar to the left means it pushes against it.")

# ---------------------------------------------------------------- Tab 4
with tab4:
    st.subheader("Predict many cells at once")
    st.write("Upload a CSV with the same columns as the training data (cell_name is optional). "
             "You get a predicted congestion type and a confidence for every row.")
    model = load_model()
    use_sample = st.checkbox("Use the project's test file instead (first 2,000 rows)")
    uploaded = st.file_uploader("CSV file", type="csv")

    data = None
    if use_sample and TEST_PATH.exists():
        data = pd.read_csv(TEST_PATH).head(2000)
    elif uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
        except Exception:
            st.error("This file could not be read as a CSV.")

    if data is not None:
        try:
            result = predict_batch(model, data)
        except ValueError as e:
            st.error(str(e))
        else:
            st.success(f"Predicted {len(result):,} rows.")
            st.bar_chart(result["Predicted_Congestion"].value_counts())
            st.dataframe(result.head(1000), width="stretch")
            st.download_button("Download predictions (CSV)", result.to_csv(index=False).encode("utf-8"),
                               file_name="predictions.csv", mime="text/csv")