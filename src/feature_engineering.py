import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add analytical + business features for ML and insights.
    """

    # -------------------------------
    # 📊 1. Engagement Metrics
    # -------------------------------

    total_engagement = (
        df['likes'] + df['comments'] + df['shares'] + df['saves']
    )

    # Engagement Rate (safe division)
    df['engagement_rate'] = total_engagement / (df['followers'] + 1)

    # Engagement Score (weighted business metric)
    df['engagement_score'] = (
        df['likes'] * 1 +
        df['comments'] * 2 +
        df['shares'] * 3 +
        df['saves'] * 4
    )

    # -------------------------------
    # 🕒 2. Time-Based Features
    # -------------------------------

    df['time_bucket'] = pd.cut(
    df['post_hour'],
    bins=[-1, 5, 11, 16, 21, 23],
    labels=["Late Night", "Morning", "Afternoon", "Evening", "Night"]
)

    # Peak hour flag (vectorized)
    df['is_peak_hour'] = ((df['post_hour'] >= 18) & (df['post_hour'] <= 21)).astype(int)

    # -------------------------------
    # ✍️ 3. Content Quality Features
    # -------------------------------

    # Caption/Hashtag balance
    df['caption_hashtag_ratio'] = df['caption_length'] / (df['hashtags_count'] + 1)

    # Optimal hashtag range
    df['optimal_hashtags'] = ((df['hashtags_count'] >= 8) & (df['hashtags_count'] <= 15)).astype(int)

    # Optimal caption length
    df['optimal_caption_length'] = ((df['caption_length'] >= 80) & (df['caption_length'] <= 180)).astype(int)

    # -------------------------------
    # 📈 4. Growth & Scaling Features
    # -------------------------------

    # Log transform for stability
    df['log_followers'] = np.log1p(df['followers'])

    # Engagement per follower
    df['engagement_per_follower'] = total_engagement / (df['followers'] + 1)

    # -------------------------------
    # 🎯 5. Performance Label
    # -------------------------------

    high_threshold = df['engagement_score'].quantile(0.75)
    mid_threshold = df['engagement_score'].quantile(0.40)

    conditions = [
        df['engagement_score'] >= high_threshold,
        df['engagement_score'] >= mid_threshold
    ]

    choices = ["High", "Medium"]

    df['performance_category'] = np.select(conditions, choices, default="Low")

    # -------------------------------
    # ✅ Final Cleanup
    # -------------------------------

    df = df.copy()  # avoid SettingWithCopyWarning

    return df