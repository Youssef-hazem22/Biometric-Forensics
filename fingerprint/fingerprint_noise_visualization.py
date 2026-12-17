import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = SCRIPT_DIR / "Results"

NOISE_CSV = RESULTS_DIR / "fingerprint_noise_results.csv"
IDENTIFICATION_CSV = RESULTS_DIR / "fingerprint_identification_results.csv"
VERIFICATION_CSV = RESULTS_DIR / "fingerprint_verification_results.csv"

RESULTS_DIR.mkdir(exist_ok=True)


# ==========================================
# LOAD RESULTS
# ==========================================

noise_df = pd.read_csv(NOISE_CSV)
identification_df = pd.read_csv(IDENTIFICATION_CSV)
verification_df = pd.read_csv(VERIFICATION_CSV)

# Exclude validation row from final testing charts
verification_df = verification_df[
    verification_df["Alteration_Level"] != "Validation"
].copy()

print("Loading Fingerprint Results...")
print(f"Noise Experiments: {len(noise_df)}")
print(f"Identification Experiments: {len(identification_df)}")
print(f"Verification Experiments: {len(verification_df)}")


# ==========================================
# 1. NOISE IDENTIFICATION ACCURACY
# ==========================================

noise_df["Experiment"] = noise_df.apply(
    lambda row: (
        "Clean"
        if row["Noise_Type"] == "Clean"
        else f'{row["Noise_Type"]} {row["Noise_Level"]}'
    ),
    axis=1
)

plt.figure(figsize=(14, 7))
plt.bar(noise_df["Experiment"], noise_df["Accuracy"])

plt.axhline(
    y=90.13,
    linestyle="--",
    label="Clean Baseline (90.13%)"
)

plt.title("Fingerprint Identification Accuracy under Different Noise Types")
plt.xlabel("Noise Type and Level")
plt.ylabel("Accuracy (%)")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, 100)
plt.legend()
plt.tight_layout()

plt.savefig(RESULTS_DIR / "fingerprint_accuracy_comparison.png", dpi=300)
plt.close()


# ==========================================
# 2. NOISE IDENTIFICATION ERROR RATE
# ==========================================

plt.figure(figsize=(14, 7))
plt.bar(noise_df["Experiment"], noise_df["Error_Rate"])

plt.axhline(
    y=9.87,
    linestyle="--",
    label="Clean Baseline (9.87%)"
)

plt.title("Fingerprint Identification Error Rate under Different Noise Types")
plt.xlabel("Noise Type and Level")
plt.ylabel("Error Rate (%)")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, 100)
plt.legend()
plt.tight_layout()

plt.savefig(RESULTS_DIR / "fingerprint_error_rate_comparison.png", dpi=300)
plt.close()


# ==========================================
# 3. FEATURE EXTRACTION FAILURES
# ==========================================

blur_df = noise_df[noise_df["Noise_Type"] == "Gaussian Blur"]

plt.figure(figsize=(9, 6))

plt.bar(
    blur_df["Noise_Level"].astype(str),
    blur_df["Feature_Extraction_Failures"]
)

plt.title("ORB Feature Extraction Failures under Gaussian Blur")
plt.xlabel("Gaussian Blur Kernel Size")
plt.ylabel("Number of Failed Images")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "fingerprint_feature_extraction_failures.png",
    dpi=300
)

plt.close()


# ==========================================
# 4. ALTERED FINGERPRINT IDENTIFICATION ACCURACY
# ==========================================

identification_df["Experiment"] = (
    identification_df["Alteration_Level"]
    + " - "
    + identification_df["Alteration_Type"]
)

plt.figure(figsize=(12, 7))

plt.bar(
    identification_df["Experiment"],
    identification_df["Accuracy"]
)

plt.title("Fingerprint Identification Accuracy under Different Alterations")
plt.xlabel("Alteration Level and Type")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "fingerprint_altered_identification_accuracy.png",
    dpi=300
)

plt.close()


# ==========================================
# 5. ALTERED FINGERPRINT IDENTIFICATION ERROR RATE
# ==========================================

plt.figure(figsize=(12, 7))

plt.bar(
    identification_df["Experiment"],
    identification_df["Error_Rate"]
)

plt.title("Fingerprint Identification Error Rate under Different Alterations")
plt.xlabel("Alteration Level and Type")
plt.ylabel("Error Rate (%)")
plt.ylim(0, 100)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "fingerprint_altered_identification_error_rate.png",
    dpi=300
)

plt.close()


# ==========================================
# PREPARE VERIFICATION LABELS
# ==========================================

verification_df["Experiment"] = (
    verification_df["Alteration_Level"]
    + " - "
    + verification_df["Alteration_Type"]
)


# ==========================================
# 6. FINGERPRINT VERIFICATION FAR
# ==========================================

plt.figure(figsize=(12, 7))

plt.bar(
    verification_df["Experiment"],
    verification_df["FAR"]
)

plt.title("Fingerprint Verification False Acceptance Rate (FAR)")
plt.xlabel("Alteration Level and Type")
plt.ylabel("FAR (%)")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "fingerprint_verification_far_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 7. FINGERPRINT VERIFICATION FRR
# ==========================================

plt.figure(figsize=(12, 7))

plt.bar(
    verification_df["Experiment"],
    verification_df["FRR"]
)

plt.title("Fingerprint Verification False Rejection Rate (FRR)")
plt.xlabel("Alteration Level and Type")
plt.ylabel("FRR (%)")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "fingerprint_verification_frr_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 8. FINGERPRINT VERIFICATION TAR
# ==========================================

plt.figure(figsize=(12, 7))

plt.bar(
    verification_df["Experiment"],
    verification_df["TAR"]
)

plt.title("Fingerprint Verification True Acceptance Rate (TAR)")
plt.xlabel("Alteration Level and Type")
plt.ylabel("TAR (%)")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "fingerprint_verification_tar_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 9. FINGERPRINT VERIFICATION HTER
# ==========================================

plt.figure(figsize=(12, 7))

plt.bar(
    verification_df["Experiment"],
    verification_df["HTER"]
)

plt.title("Fingerprint Verification Half Total Error Rate (HTER)")
plt.xlabel("Alteration Level and Type")
plt.ylabel("HTER (%)")
plt.xticks(rotation=45, ha="right")
plt.ylim(0, 100)
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "fingerprint_verification_hter_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# COMPLETED
# ==========================================

print("\nVisualization Completed Successfully!")
print(f"\nCharts saved in: {RESULTS_DIR}")

for file in sorted(RESULTS_DIR.glob("*.png")):
    print(file.name)