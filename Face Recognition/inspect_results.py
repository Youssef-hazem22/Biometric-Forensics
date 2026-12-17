import pandas as pd

files = [
    "all_noise_comparison.csv",
    "all_face_verification_results.csv"
]

for file in files:
    print(f"\n{'=' * 50}")
    print(f"File: {file}")
    print("=" * 50)

    df = pd.read_csv(file)

    print("Columns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())