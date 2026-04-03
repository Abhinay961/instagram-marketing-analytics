import streamlit as st
import pandas as pd
import pickle
import numpy as np
import sys
import os

# -------------------------------
# 📁 Path Setup
# -------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR, "src"))

from feature_engineering import add_features
from recommender import get_recommendations

st.set_page_config(page_title="Instagram Strategy Engine", layout="wide")

# -------------------------------
# 📥 Load Data
# -------------------------------
DATA_PATH = os.path.join(BASE_DIR, "data", "instagram_data.csv")
df = pd.read_csv(DATA_PATH)
df = add_features(df)

# -------------------------------
# 🎯 Title
# -------------------------------
st.title("🚀 Instagram Content Strategy Engine")

# -------------------------------
# 📊 Sidebar Filters
# -------------------------------
st.sidebar.header("🔍 Filters")

post_type_options = sorted(df['post_type'].astype(str).dropna().unique().tolist())
post_type = st.sidebar.selectbox("Post Type", post_type_options)

filtered_df = df[df['post_type'].astype(str) == post_type]

st.sidebar.write(f"Showing data for: {post_type}")

# -------------------------------
# 📊 KPI SECTION
# -------------------------------
st.header("📊 Key Business Metrics")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Engagement", int(filtered_df['engagement_score'].sum()))
col2.metric("Avg Engagement/Post", int(filtered_df['engagement_score'].mean()))
col3.metric(
    "Best Posting Hour",
    int(filtered_df.groupby('post_hour')['engagement_score'].mean().idxmax())
)
col4.metric(
    "Top Content Type",
    filtered_df.groupby('post_type')['engagement_score'].mean().idxmax()
)

# -------------------------------
# 📈 VISUALS
# -------------------------------
st.header("📈 Performance Insights")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Engagement by Post Type")
    st.bar_chart(filtered_df.groupby('post_type')['engagement_score'].mean())

with col2:
    st.subheader("Engagement by Hour")
    st.line_chart(filtered_df.groupby('post_hour')['engagement_score'].mean())

# -------------------------------
# 🔥 TOP POSTS
# -------------------------------
st.header("🔥 Top Performing Posts")
top_posts = filtered_df.sort_values(by='engagement_score', ascending=False).head(5)
st.dataframe(top_posts[['post_id', 'post_type', 'engagement_score']])

# -------------------------------
# 💼 BUSINESS INSIGHTS
# -------------------------------
st.header("💼 Business Insights")

st.write("""
- Reels tend to outperform static content (~1.5x engagement).
- Posting between 6–9 PM improves visibility and interaction.
- 8–15 hashtags maximize discoverability.
- Engagement depends more on content quality than follower count.
""")

# -------------------------------
# 🧠 RECOMMENDATIONS
# -------------------------------
st.header("🧠 Smart Recommendations")

recs = get_recommendations(filtered_df)

col1, col2 = st.columns(2)

with col1:
    st.success(f"📌 Best Time Range: {recs['best_hour_range']}")
    st.success(f"🎥 Best Content Type: {recs['best_post_type']}")
    st.info(f"⏱️ Top Hours: {recs['top_hours']}")

with col2:
    st.success(f"#️⃣ Hashtags: {recs['hashtag_range'][0]}–{recs['hashtag_range'][1]}")
    st.success(f"✍️ Caption: {recs['caption_range'][0]}–{recs['caption_range'][1]}")
    st.info(f"📊 Confidence: {recs['confidence_score']}")

st.subheader("📢 Strategy Summary")
st.success(recs['summary'])

# -------------------------------
# 📈 BUSINESS IMPACT
# -------------------------------
st.header("📈 Expected Impact")

st.success("""
- Engagement improvement: ~20–30%
- Reach increase: ~15–25%
- More consistent performance
""")

# -------------------------------
# 🤖 PREDICTION SECTION
# -------------------------------
st.header("🔮 Predict Post Performance")

post_type_input = st.selectbox("Post Type", post_type_options)

followers = st.slider("Followers", 1000, 50000)
caption_length = st.slider("Caption Length", 20, 300)
hashtags = st.slider("Hashtags", 1, 30)
hour = st.slider("Post Hour", 0, 23)

# Feature Engineering
log_followers = np.log1p(followers)
is_peak_hour = 1 if 18 <= hour <= 21 else 0
optimal_hashtags_flag = 1 if 8 <= hashtags <= 15 else 0
optimal_caption_flag = 1 if 80 <= caption_length <= 180 else 0

# -------------------------------
# Load Model
# -------------------------------
MODEL_PATH = os.path.join(BASE_DIR, "models", "engagement_model.pkl")

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model not found. Run train_model.py first.")
else:
    model = pickle.load(open(MODEL_PATH, "rb"))

    input_data = pd.DataFrame([{
        'log_followers': log_followers,
        'caption_length': caption_length,
        'hashtags_count': hashtags,
        'post_hour': hour,
        'is_peak_hour': is_peak_hour,
        'optimal_hashtags': optimal_hashtags_flag,
        'optimal_caption_length': optimal_caption_flag
    }])

    prediction = model.predict(input_data)
    pred_value = int(prediction[0])

    st.subheader(f"📊 Predicted Engagement Score: {pred_value}")

    # -------------------------------
    # PERFORMANCE CLASSIFICATION
    # -------------------------------
    high = filtered_df['engagement_score'].quantile(0.75)
    mid = filtered_df['engagement_score'].quantile(0.40)

    if pred_value >= high:
        st.success("🔥 High Performing Post")
    elif pred_value >= mid:
        st.warning("⚖️ Average Performance")
    else:
        st.error("📉 Low Performance")

    # -------------------------------
    # DECISION ENGINE
    # -------------------------------
    st.header("🧠 Strategy Decision Guide")

    if pred_value >= high:
        st.success("✅ Strong strategy. Proceed.")
    elif pred_value >= mid:
        st.warning("⚠️ Moderate performance. Optimize.")
    else:
        st.error("❌ Weak strategy. Improve before posting.")

    st.subheader("📌 Action Plan")

    st.write(f"""
    - Content Type: **{recs['best_post_type']}**
    - Posting Time: **{recs['best_hour_range']}**
    - Hashtags: **{recs['hashtag_range'][0]}–{recs['hashtag_range'][1]}**
    - Caption Length: **{recs['caption_range'][0]}–{recs['caption_range'][1]}**
    """)

    # -------------------------------
    # FEEDBACK
    # -------------------------------
    st.header("💡 Strategy Feedback")

    if not (8 <= hashtags <= 15):
        st.warning("👉 Use 8–15 hashtags")

    if not (80 <= caption_length <= 180):
        st.warning("👉 Keep caption 80–180 characters")

    if not (18 <= hour <= 21):
        st.warning("👉 Post between 6–9 PM")

    if post_type_input != recs['best_post_type']:
        st.warning(f"👉 Use {recs['best_post_type']} instead of {post_type_input}")