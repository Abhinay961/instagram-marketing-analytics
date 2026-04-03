import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """
    Load dataset from CSV file.
    """
    try:
        df = pd.read_csv(path)
        print(f"✅ Data loaded successfully from {path}")
        return df
    except Exception as e:
        raise Exception(f"❌ Error loading data: {e}")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean dataset:
    - Remove duplicates
    - Handle missing values
    - Ensure correct data types
    """

    # -------------------------------
    # 🔹 Remove duplicates
    # -------------------------------
    initial_rows = df.shape[0]
    df = df.drop_duplicates()
    print(f"Removed {initial_rows - df.shape[0]} duplicate rows")

    # -------------------------------
    # 🔹 Handle missing values
    # -------------------------------
    if df.isnull().sum().sum() > 0:
        print("⚠️ Missing values found, dropping rows...")
        df = df.dropna()

    # -------------------------------
    # 🔹 Fix data types
    # -------------------------------
    df['post_type'] = df['post_type'].astype('category')

    numeric_cols = [
        'likes', 'comments', 'shares', 'saves',
        'followers', 'caption_length', 'hashtags_count', 'post_hour'
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop rows again if coercion created NaNs
    df = df.dropna()

    # -------------------------------
    # 🔹 Basic sanity checks
    # -------------------------------
    df = df[df['followers'] > 0]  # avoid division issues
    df = df[df['post_hour'].between(0, 23)]

    print("✅ Data cleaning completed")

    return df