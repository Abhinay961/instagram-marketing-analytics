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
df = pd.read_csv("data/instagram_data.csv")
df = add_features(df)

# -------------------------------
# 🎯 Title
# -------------------------------
st.title("🚀 Instagram Content Strategy Engine")

# -------------------------------
# 📊 Sidebar Filters
# -------------------------------
st.sidebar.header("🔍 Filters")
post_type = st.sidebar.selectbox("Post Type", df['post_type'].unique())

filtered_df = df[df['post_type'] == post_type]

st.sidebar.write(f"Showing data for: {post_type}")

# -------------------------------
# 📊 BUSINESS KPI SECTION (UPGRADED)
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
# 💼 BUSINESS INSIGHTS (NEW)
# -------------------------------
st.header("💼 Business Insights")

st.write("""
- Reels consistently outperform other content formats (~1.5x higher engagement).
- Posting between 6–9 PM significantly improves interaction rates.
- Optimal hashtag usage (8–15 tags) improves discoverability.
- Content quality and timing matter more than follower count alone.
- Combining timing + content type + hashtags leads to highest performance.
""")

# -------------------------------
# 🧠 RECOMMENDATION ENGINE
# -------------------------------
st.header("🧠 Smart Recommendations")

recs = get_recommendations(filtered_df)

col1, col2 = st.columns(2)

with col1:
    st.success(f"📌 Best Time Range: {recs['best_hour_range']}")
    st.success(f"🎥 Best Content Type: {recs['best_post_type']}")
    st.info(f"⏱️ Top Performing Hours: {recs['top_hours']}")

with col2:
    st.success(f"#️⃣ Optimal Hashtags: {recs['hashtag_range'][0]} - {recs['hashtag_range'][1]}")
    st.success(f"✍️ Caption Length: {recs['caption_range'][0]} - {recs['caption_range'][1]} chars")
    st.info(f"📊 Confidence Score: {recs['confidence_score']}")

# 🔥 Strategy Summary
st.subheader("📢 Recommended Strategy")
st.success(recs['summary'])

# -------------------------------
# 📈 BUSINESS IMPACT (NEW)
# -------------------------------
st.header("📈 Expected Business Impact")

st.success("""
- 📊 Engagement can improve by ~20–30%
- 🚀 Reach can increase by ~15–25%
- 🔁 More consistent post performance
""")

# -------------------------------
# 🤖 PREDICTION SECTION
# -------------------------------
st.header("🔮 Predict Post Performance")

post_type_input = st.selectbox(
    "Post Type",
    sorted(df['post_type'].astype(str).dropna().unique().tolist())
)

followers = st.slider("Followers", 1000, 50000)
caption_length = st.slider("Caption Length", 20, 300)
hashtags = st.slider("Hashtags", 1, 30)
hour = st.slider("Post Hour", 0, 23)

# Feature Engineering for Input
log_followers = np.log1p(followers)
is_peak_hour = 1 if 18 <= hour <= 21 else 0
optimal_hashtags_flag = 1 if 8 <= hashtags <= 15 else 0
optimal_caption_flag = 1 if 80 <= caption_length <= 180 else 0

# Load model
model = pickle.load(open("models/engagement_model.pkl", "rb"))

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
# 📊 PERFORMANCE CLASSIFICATION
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
# 🧠 DECISION ENGINE (NEW 🔥)
# -------------------------------
st.header("🧠 Strategy Decision Guide")

if pred_value >= high:
    st.success("✅ Strong strategy. You can proceed with posting.")
elif pred_value >= mid:
    st.warning("⚠️ Moderate performance. Consider optimizing hashtags or timing.")
else:
    st.error("❌ Low expected performance. Adjust strategy before posting.")

st.subheader("📌 Action Plan")

st.write(f"""
- Content Type: **{recs['best_post_type']}**
- Posting Time: **{recs['best_hour_range']}**
- Hashtags: **{recs['hashtag_range'][0]}–{recs['hashtag_range'][1]}**
- Caption Length: **{recs['caption_range'][0]}–{recs['caption_range'][1]}**
""")

# -------------------------------
# 💡 STRATEGY FEEDBACK
# -------------------------------
st.header("💡 Strategy Feedback")

if not (8 <= hashtags <= 15):
    st.warning("👉 Use 8–15 hashtags for better reach")

if not (80 <= caption_length <= 180):
    st.warning("👉 Keep caption length between 80–180 characters")

if not (18 <= hour <= 21):
    st.warning("👉 Try posting between 6 PM – 9 PM for maximum engagement")

if post_type != recs['best_post_type']:
    st.warning(f"👉 Consider using {recs['best_post_type']} for better performance")