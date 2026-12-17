from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

FACE_DIR = BASE_DIR / "Face Recognition" / "results"
FINGERPRINT_DIR = BASE_DIR / "fingerprint" / "Results"

OUTPUT_DIR = BASE_DIR / "Final_Comparison"
OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# LOAD RESULTS
# ==========================================

print("Loading Face Recognition Results...")

face = pd.read_csv(
    FACE_DIR / "comprehensive_face_comparison.csv"
)

print("Loading Fingerprint Recognition Results...")

fingerprint_noise = pd.read_csv(
    FINGERPRINT_DIR / "fingerprint_noise_results.csv"
)

fingerprint_identification = pd.read_csv(
    FINGERPRINT_DIR / "fingerprint_identification_results.csv"
)

fingerprint_verification = pd.read_csv(
    FINGERPRINT_DIR / "fingerprint_verification_results.csv"
)

print("All results loaded successfully!")


# ==========================================
# 1. BASELINE COMPARISON
# ==========================================

print("\nCreating Baseline Comparison...")

face_clean = face[face["Experiment"] == "Clean"].iloc[0]

fingerprint_clean = fingerprint_noise[
    fingerprint_noise["Noise_Type"] == "Clean"
].iloc[0]

baseline = pd.DataFrame([
    {
        "System": "Face Recognition",
        "Identification_Error_Rate": face_clean[
            "Identification_Error_Rate"
        ]
    },
    {
        "System": "Fingerprint Recognition",
        "Identification_Error_Rate": fingerprint_clean[
            "Error_Rate"
        ]
    }
])

baseline.to_csv(
    OUTPUT_DIR / "baseline_comparison.csv",
    index=False
)


# ==========================================
# 2. NOISE COMPARISON
# ==========================================

print("Creating Noise Comparison...")

face_noise_rows = face[
    face["Experiment"].str.startswith(
        ("Gaussian", "Salt Pepper", "Blur")
    )
].copy()

face_noise_rows["Noise_Type"] = face_noise_rows[
    "Experiment"
].apply(
    lambda x:
    "Gaussian" if x.startswith("Gaussian")
    else "Salt & Pepper" if x.startswith("Salt Pepper")
    else "Gaussian Blur"
)

face_noise_rows["Noise_Level"] = face_noise_rows[
    "Experiment"
].str.extract(r"(\d+\.?\d*)")[0].astype(float)

face_noise = face_noise_rows[
    ["Noise_Type", "Noise_Level", "Identification_Error_Rate"]
].copy()

face_noise.rename(
    columns={
        "Identification_Error_Rate": "Face_Error_Rate"
    },
    inplace=True
)

fingerprint_noise_comparison = fingerprint_noise[
    fingerprint_noise["Noise_Type"] != "Clean"
].copy()

fingerprint_noise_comparison.rename(
    columns={
        "Error_Rate": "Fingerprint_Error_Rate"
    },
    inplace=True
)

noise_comparison = pd.merge(
    face_noise,
    fingerprint_noise_comparison[
        ["Noise_Type", "Noise_Level", "Fingerprint_Error_Rate"]
    ],
    on=["Noise_Type", "Noise_Level"],
    how="inner"
)

noise_comparison.to_csv(
    OUTPUT_DIR / "noise_error_comparison.csv",
    index=False
)


# ==========================================
# 3. ERROR RATE INCREASE
# ==========================================

print("Calculating Error Rate Increase...")

face_baseline = face_clean["Identification_Error_Rate"]
fingerprint_baseline = fingerprint_clean["Error_Rate"]

noise_comparison["Face_Error_Increase"] = (
    noise_comparison["Face_Error_Rate"] - face_baseline
)

noise_comparison["Fingerprint_Error_Increase"] = (
    noise_comparison["Fingerprint_Error_Rate"] - fingerprint_baseline
)

noise_comparison.to_csv(
    OUTPUT_DIR / "noise_error_comparison.csv",
    index=False
)


# ==========================================
# 4. ALTERATION COMPARISON
# ==========================================

print("Creating Fingerprint Alteration Results...")

fingerprint_identification.to_csv(
    OUTPUT_DIR / "fingerprint_alteration_error_rates.csv",
    index=False
)


# ==========================================
# 5. VERIFICATION HTER RESULTS
# ==========================================

print("Creating Verification HTER Results...")

face_verification = face[
    ["Experiment", "Verification_HTER"]
].copy()

face_verification.rename(
    columns={
        "Experiment": "Condition",
        "Verification_HTER": "HTER"
    },
    inplace=True
)

fingerprint_verification_output = fingerprint_verification[
    fingerprint_verification["Alteration_Level"] != "Validation"
].copy()

fingerprint_verification_output["Condition"] = (
    fingerprint_verification_output["Alteration_Level"]
    + " - "
    + fingerprint_verification_output["Alteration_Type"]
)

fingerprint_verification_output = fingerprint_verification_output[
    ["Condition", "HTER"]
]

face_verification["System"] = "Face Recognition"

fingerprint_verification_output["System"] = (
    "Fingerprint Recognition"
)

verification_comparison = pd.concat(
    [
        face_verification,
        fingerprint_verification_output
    ],
    ignore_index=True
)

verification_comparison.to_csv(
    OUTPUT_DIR / "verification_hter_results.csv",
    index=False
)


# ==========================================
# 6. BASELINE CHART
# ==========================================

print("Generating Baseline Chart...")

plt.figure(figsize=(8, 5))

plt.bar(
    baseline["System"],
    baseline["Identification_Error_Rate"]
)

plt.title("Baseline Identification Error Rate")
plt.ylabel("Error Rate (%)")
plt.xlabel("Biometric System")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "baseline_error_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 7. NOISE ERROR RATE CHARTS
# ==========================================

print("Generating Noise Comparison Charts...")

noise_types = [
    "Gaussian",
    "Salt & Pepper",
    "Gaussian Blur"
]

for noise_type in noise_types:

    data = noise_comparison[
        noise_comparison["Noise_Type"] == noise_type
    ].sort_values("Noise_Level")

    if data.empty:
        continue

    plt.figure(figsize=(9, 5))

    plt.plot(
        data["Noise_Level"],
        data["Face_Error_Rate"],
        marker="o",
        label="Face Recognition"
    )

    plt.plot(
        data["Noise_Level"],
        data["Fingerprint_Error_Rate"],
        marker="s",
        label="Fingerprint Recognition"
    )

    plt.title(f"{noise_type} - Identification Error Rate")
    plt.xlabel("Noise Level / Kernel Size")
    plt.ylabel("Error Rate (%)")

    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    filename = noise_type.lower().replace(" ", "_").replace("&", "and")

    plt.savefig(
        OUTPUT_DIR / f"{filename}_error_comparison.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 8. FINGERPRINT ALTERATION CHART
# ==========================================

print("Generating Fingerprint Alteration Chart...")

alteration_data = fingerprint_identification.copy()

plt.figure(figsize=(10, 6))

for alteration_type in ["CR", "Obl", "Zcut"]:

    data = alteration_data[
        alteration_data["Alteration_Type"] == alteration_type
    ]

    data = data.set_index("Alteration_Level").reindex(
        ["Easy", "Medium", "Hard"]
    )

    plt.plot(
        data.index,
        data["Error_Rate"],
        marker="o",
        label=alteration_type
    )

plt.title("Fingerprint Identification Error Rate - Alterations")
plt.xlabel("Alteration Level")
plt.ylabel("Error Rate (%)")

plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fingerprint_alteration_error_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 9. FINGERPRINT VERIFICATION HTER CHART
# ==========================================

print("Generating Fingerprint Verification HTER Chart...")

fp_hter = fingerprint_verification_output.copy()

plt.figure(figsize=(11, 6))

plt.bar(
    fp_hter["Condition"],
    fp_hter["HTER"]
)

plt.title("Fingerprint Verification HTER")
plt.xlabel("Alteration Condition")
plt.ylabel("HTER (%)")

plt.xticks(rotation=45, ha="right")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "fingerprint_verification_hter.png",
    dpi=300
)

plt.close()


# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 55)
print("FINAL COMPARISON SUMMARY")
print("=" * 55)

print("\nIdentification Baseline:")

print(
    baseline.to_string(index=False)
)

print("\nAverage Noise Error Rate:")

print(
    noise_comparison.groupby("Noise_Type")[
        ["Face_Error_Rate", "Fingerprint_Error_Rate"]
    ].mean().round(2).to_string()
)

print("\nFingerprint Alteration Error Rates:")

print(
    fingerprint_identification[
        [
            "Alteration_Level",
            "Alteration_Type",
            "Error_Rate"
        ]
    ].to_string(index=False)
)

print("\nFingerprint Verification HTER:")

print(
    fingerprint_verification_output[
        ["Condition", "HTER"]
    ].to_string(index=False)
)

print("\n" + "=" * 55)
print("FINAL COMPARISON COMPLETED SUCCESSFULLY!")
print("=" * 55)

print(f"\nResults saved in:\n{OUTPUT_DIR}")