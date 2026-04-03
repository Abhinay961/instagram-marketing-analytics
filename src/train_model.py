import os
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from data_preprocessing import load_data, clean_data
from feature_engineering import add_features


# -------------------------------
# 📁 Paths
# -------------------------------
DATA_PATH = "data/instagram_data.csv"
MODEL_PATH = "models/engagement_model.pkl"


def train():
    print("🚀 Starting training pipeline...")

    # -------------------------------
    # 📥 Load + Process Data
    # -------------------------------
    df = load_data(DATA_PATH)
    df = clean_data(df)
    df = add_features(df)

    # -------------------------------
    # 🎯 Features & Target
    # -------------------------------
    feature_cols = [
        'log_followers',
        'caption_length',
        'hashtags_count',
        'post_hour',
        'is_peak_hour',
        'optimal_hashtags',
        'optimal_caption_length'
    ]

    X = df[feature_cols]
    y = df['engagement_score']   # ✅ FIXED (was engagement_rate)

    # -------------------------------
    # 🔀 Train-Test Split
    # -------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # -------------------------------
    # 🤖 Model Training
    # -------------------------------
    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # -------------------------------
    # 📊 Evaluation
    # -------------------------------
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    print("\n📊 Model Performance:")
    print(f"MAE: {mae:.2f}")
    print(f"R2 Score: {r2:.4f}")

    # -------------------------------
    # 📁 Save Model
    # -------------------------------
    os.makedirs("models", exist_ok=True)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    print(f"\n✅ Model saved to {MODEL_PATH}")

    # -------------------------------
    # 💡 Feature Importance (Insight)
    # -------------------------------
    feature_importance = pd.Series(
        model.feature_importances_, index=feature_cols
    ).sort_values(ascending=False)

    print("\n🔥 Feature Importance:")
    print(feature_importance)


if __name__ == "__main__":
    train()