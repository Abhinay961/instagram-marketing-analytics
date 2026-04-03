import pandas as pd


def get_recommendations(df: pd.DataFrame) -> dict:
    """
    Generate robust marketing recommendations based on aggregated patterns.
    """

    # -------------------------------
    # 📊 Best Posting Hour (Top 3)
    # -------------------------------
    hourly_perf = df.groupby('post_hour')['engagement_score'].mean()
    top_hours = hourly_perf.sort_values(ascending=False).head(3)

    best_hour = int(top_hours.index[0])
    best_hour_range = f"{best_hour}:00 - {best_hour+1}:00"

    # -------------------------------
    # 🎥 Best Content Type
    # -------------------------------
    post_type_perf = df.groupby('post_type')['engagement_score'].mean()
    best_post_type = post_type_perf.idxmax()

    # -------------------------------
    # #️⃣ Optimal Hashtag Range
    # -------------------------------
    hashtag_perf = df.groupby('hashtags_count')['engagement_score'].mean()

    # Take top 5 performing hashtag counts → convert to range
    top_hashtags = hashtag_perf.sort_values(ascending=False).head(5).index
    min_tags = int(min(top_hashtags))
    max_tags = int(max(top_hashtags))

    # -------------------------------
    # ✍️ Optimal Caption Length Range
    # -------------------------------
    caption_perf = df.groupby('caption_length')['engagement_score'].mean()

    top_captions = caption_perf.sort_values(ascending=False).head(20).index
    min_caption = int(min(top_captions))
    max_caption = int(max(top_captions))

    # -------------------------------
    # 📈 Confidence Score (stability)
    # -------------------------------
    confidence_score = round(top_hours.values[0] / df['engagement_score'].mean(), 2)

    # -------------------------------
    # 💡 Strategy Summary
    # -------------------------------
    summary = (
        f"Post {best_post_type}s around {best_hour}:00 with "
        f"{min_tags}-{max_tags} hashtags and captions of "
        f"{min_caption}-{max_caption} characters."
    )

    return {
        "best_hour": best_hour,
        "best_hour_range": best_hour_range,
        "top_hours": list(top_hours.index),

        "best_post_type": best_post_type,

        "hashtag_range": (min_tags, max_tags),
        "caption_range": (min_caption, max_caption),

        "confidence_score": confidence_score,

        "summary": summary
    }