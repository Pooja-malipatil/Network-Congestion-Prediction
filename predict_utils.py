"""Helper functions used by the dashboard and the tests."""
import pandas as pd

IDENTIFIER = "cell_name"


def predict_batch(model, df):
    """Predict congestion type for many rows.

    Raises ValueError (listing the missing columns) if the file does not have the
    columns the model needs. Extra columns such as cell_name are ignored.
    """
    needed = list(model.feature_names_in_)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing[:8])
                         + (" ..." if len(missing) > 8 else ""))
    X = df[needed]
    proba = model.predict_proba(X)
    classes = model.named_steps["model"].classes_
    out = pd.DataFrame({"Predicted_Congestion": classes[proba.argmax(axis=1)],
                        "Confidence": proba.max(axis=1).round(3)}, index=df.index)
    if IDENTIFIER in df.columns:
        out.insert(0, IDENTIFIER, df[IDENTIFIER])
    return out


def explain_prediction(model, row, features, typical_values):
    """Which inputs support the predicted class?

    For each feature we replace its value by a typical value (the training median)
    and see how much the probability of the predicted class drops.
    A bigger drop means that input supports the prediction more.
    """
    classes = list(model.named_steps["model"].classes_)
    base_proba = model.predict_proba(row)[0]
    k = int(base_proba.argmax())
    changed = pd.concat([row] * len(features), ignore_index=True)
    for i, f in enumerate(features):
        changed.loc[i, f] = typical_values[f]
    new_proba = model.predict_proba(changed)[:, k]
    effects = pd.Series(base_proba[k] - new_proba, index=features)
    return classes[k], effects.sort_values()