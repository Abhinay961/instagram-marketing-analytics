import pandas as pd
import numpy as np

np.random.seed(42)

n = 6000

post_ids = np.arange(1, n + 1)

# Post Types
post_types = np.random.choice(
    ["Reel", "Carousel", "Image"],
    size=n,
    p=[0.45, 0.30, 0.25]  # reels slightly dominant
)

# Followers distribution (realistic skew)
followers = np.random.randint(1000, 50000, size=n)

# Posting hour
post_hour = np.random.randint(0, 24, size=n)

# Caption length
caption_length = np.random.randint(20, 300, size=n)

# Hashtags
hashtags_count = np.random.randint(1, 30, size=n)

# Initialize arrays
likes = []
comments = []
shares = []
saves = []

for i in range(n):
    base_engagement = 0

    # 📌 Post type effect
    if post_types[i] == "Reel":
        base_engagement += np.random.uniform(0.08, 0.15)
    elif post_types[i] == "Carousel":
        base_engagement += np.random.uniform(0.05, 0.10)
    else:  # Image
        base_engagement += np.random.uniform(0.03, 0.07)

    # 📌 Time effect (evening boost)
    if 18 <= post_hour[i] <= 21:
        base_engagement *= 1.25
    elif 12 <= post_hour[i] <= 17:
        base_engagement *= 1.1
    elif 0 <= post_hour[i] <= 5:
        base_engagement *= 0.7

    # 📌 Hashtag optimization (sweet spot: 8–15)
    if 8 <= hashtags_count[i] <= 15:
        base_engagement *= 1.15
    elif hashtags_count[i] > 20:
        base_engagement *= 0.9

    # 📌 Caption quality (medium length best)
    if 80 <= caption_length[i] <= 180:
        base_engagement *= 1.1
    elif caption_length[i] > 250:
        base_engagement *= 0.95

    # 📌 Follower scaling (larger accounts → lower % engagement)
    engagement_rate = base_engagement * (10000 / followers[i])

    # Clamp realistic range
    engagement_rate = max(0.01, min(engagement_rate, 0.25))

    total_engagement = int(engagement_rate * followers[i])

    # Split engagement realistically
    like_ratio = np.random.uniform(0.65, 0.80)
    comment_ratio = np.random.uniform(0.05, 0.10)
    share_ratio = np.random.uniform(0.05, 0.10)
    save_ratio = 1 - (like_ratio + comment_ratio + share_ratio)

    likes.append(int(total_engagement * like_ratio))
    comments.append(int(total_engagement * comment_ratio))
    shares.append(int(total_engagement * share_ratio))
    saves.append(int(total_engagement * save_ratio))

# Create DataFrame
df = pd.DataFrame({
    "post_id": post_ids,
    "likes": likes,
    "comments": comments,
    "shares": shares,
    "saves": saves,
    "followers": followers,
    "post_type": post_types,
    "caption_length": caption_length,
    "hashtags_count": hashtags_count,
    "post_hour": post_hour
})

# Save dataset
df.to_csv("data/instagram_data.csv", index=False)

print("✅ Realistic dataset generated: data/instagram_data.csv")