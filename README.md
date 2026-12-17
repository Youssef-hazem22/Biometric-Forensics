# Biometric Forensics: Face and Fingerprint Recognition

A biometric forensic analysis project that investigates the performance and robustness of Face Recognition and Fingerprint Recognition systems under different image degradation conditions.

The project evaluates how image noise, blur, and fingerprint alterations affect biometric identification and verification, with a primary focus on **Identification Error Rate** and **Half Total Error Rate (HTER)**.

## Project Overview

Biometric recognition systems are widely used for identity verification and identification. However, their performance can decrease when input images are noisy, blurred, or altered.

This project implements and evaluates two biometric recognition approaches:

- **Face Recognition** using the Labeled Faces in the Wild (LFW) dataset.
- **Fingerprint Recognition** using the SOCOFing dataset.

The main research question is:

> Which biometric recognition system is more robust against image degradation, based on its error rate?

## Objectives

- Implement Face Recognition and Fingerprint Recognition systems.
- Evaluate identification and verification performance.
- Investigate the impact of different image degradation techniques.
- Analyze the effect of fingerprint alterations.
- Calculate and compare biometric error metrics.
- Visualize experimental results using charts.
- Identify the strengths and limitations of each biometric modality.

## Technologies and Libraries

- Python
- OpenCV
- DeepFace
- ArcFace
- ORB (Oriented FAST and Rotated BRIEF)
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Datasets

### 1. Labeled Faces in the Wild (LFW)

Used for Face Recognition experiments.

- 3,023 face images.
- 62 identities.
- Minimum of 20 images per identity.
- Images are divided into enrollment and testing sets.

Dataset: [LFW - Scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_lfw_people.html)

### 2. SOCOFing

Used for Fingerprint Recognition experiments.

The dataset contains real fingerprint images and synthetically altered versions.

Alteration categories:

- CR: Central Rotation.
- Obl: Obliteration.
- Zcut: Z-Cut.

Alteration difficulty levels:

- Easy
- Medium
- Hard

Dataset: [SOCOFing - Kaggle](https://www.kaggle.com/datasets/ruizgara/socofing)

**Note:** The datasets are not included in this repository. Download them separately and follow the dataset structure expected by the scripts.

## Methodology

### Face Recognition

- Feature extraction using DeepFace with the ArcFace model.
- Face embeddings are represented as 512-dimensional feature vectors.
- Identity matching using cosine similarity.
- Identification using identity prototypes.
- Verification using a similarity threshold selected through validation.

### Fingerprint Recognition

- Fingerprint feature extraction using ORB.
- Feature matching between enrollment and testing fingerprints.
- Identification using fingerprint matching scores.
- Verification using genuine and impostor comparisons.
- Threshold selection using a validation dataset.

### Image Degradation Experiments

Both recognition systems are evaluated under different image degradation conditions.

#### Gaussian Noise

Different Gaussian noise levels are applied to testing images.

#### Salt & Pepper Noise

Random black and white pixels are introduced into testing images.

#### Gaussian Blur

Different Gaussian blur kernel sizes are applied to testing images.

#### Fingerprint Alterations

Fingerprint identification and verification are also evaluated using Easy, Medium, and Hard altered fingerprint images.

## Evaluation Metrics

### Identification

**Identification Accuracy**

Measures the percentage of correctly identified images.

**Identification Error Rate**

The primary identification metric.

`Error Rate = (Incorrect Predictions / Total Testing Images) × 100`

### Verification

**False Acceptance Rate (FAR)**

The percentage of impostor attempts incorrectly accepted.

**False Rejection Rate (FRR)**

The percentage of genuine attempts incorrectly rejected.

**True Acceptance Rate (TAR)**

The percentage of genuine attempts correctly accepted.

**Half Total Error Rate (HTER)**

The primary combined verification error metric.

`HTER = (FAR + FRR) / 2`

All verification metrics are reported as percentages.

## Experimental Results

### Identification Baseline

| Biometric System | Identification Error Rate |
|---|---:|
| Face Recognition | 0.33% |
| Fingerprint Recognition | 9.87% |

### Average Identification Error Rate Under Noise

| Noise Type | Face Recognition | Fingerprint Recognition |
|---|---:|---:|
| Gaussian Noise | 40.57% | 15.62% |
| Salt & Pepper Noise | 85.03% | 34.02% |
| Gaussian Blur | 18.46% | 46.77% |

These averages represent the tested noise levels for each degradation type.

### Fingerprint Alteration Results

| Alteration Level | CR Error Rate | Obl Error Rate | Zcut Error Rate |
|---|---:|---:|---:|
| Easy | 16.42% | 13.23% | 0.00% |
| Medium | 37.62% | 33.56% | 10.41% |
| Hard | 14.96% | 48.40% | 41.24% |

### Fingerprint Verification

Average HTER by alteration difficulty:

| Alteration Level | Average HTER |
|---|---:|
| Easy | 4.53% |
| Medium | 13.62% |
| Hard | 17.65% |

## Key Findings

- Face Recognition achieved a lower identification error rate in its clean baseline experiment.
- Fingerprint Recognition showed lower average identification error rates under the tested Gaussian and Salt & Pepper noise conditions.
- Face Recognition showed a lower average identification error rate under the tested Gaussian Blur conditions.
- Gaussian Blur significantly affected fingerprint feature extraction at larger kernel sizes.
- Fingerprint verification HTER generally increased with alteration difficulty.
- No single biometric modality performed best under every degradation condition.

## Project Structure

```text
Biometric-Forensics/
│
├── Face Recognition/
│   ├── results/
│   ├── extract_embeddings.py
│   ├── extract_testing_embeddings.py
│   ├── identify.py
│   ├── face_verification.py
│   ├── noise_experiments.py
│   ├── gaussian_blur_experiment.py
│   ├── salt_pepper_experiment.py
│   └── ...
│
├── fingerprint/
│   ├── Results/
│   ├── fingerprint_identification.py
│   ├── fingerprint_altered_identification.py
│   ├── fingerprint_noise_experiments.py
│   ├── fingerprint_verification..py
│   └── ...
│
├── Final_Comparison/
│   ├── baseline_comparison.csv
│   ├── noise_error_comparison.csv
│   ├── verification_hter_results.csv
│   └── comparison charts
│
├── final_comparison.py
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Biometric-Forensics.git
cd Biometric-Forensics
```

### 2. Install Python Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn opencv-python deepface
```

Additional dependencies may be required depending on the DeepFace backend and your Python environment.

### 3. Download the Datasets

Download the LFW and SOCOFing datasets separately.

Place them in the expected dataset directories and make sure the paths used by the scripts match your local dataset locations.

### 4. Run the Experiments

Run the required Python scripts from the project directory.

For example:

```bash
python final_comparison.py
```

The generated comparison tables and charts will be saved in the `Final_Comparison` directory.

## Important Experimental Limitations

- Face and fingerprint experiments use different datasets and testing populations. Direct baseline comparisons should therefore be interpreted descriptively rather than as proof of universal superiority.
- LFW images are pre-cropped, and face detection is skipped during embedding extraction.
- Fingerprint alterations are synthetic variants, not independent fingerprint sensor captures.
- Different noise parameters do not necessarily represent equivalent degradation severity across modalities.
- Verification experiments use different validation and testing conditions for the two biometric systems.

These limitations should be considered when interpreting the results.

## Future Improvements

- Evaluate the systems using additional biometric datasets.
- Test with real-world fingerprint sensor captures.
- Investigate additional image degradation techniques.
- Improve fingerprint feature extraction and matching.
- Evaluate performance across different similarity thresholds.
- Investigate multimodal biometric fusion.

## Author

**Youssef Hazem**

GitHub: [Youssef-hazem22](https://github.com/Youssef-hazem22)

---

*Academic project focused on biometric recognition, forensic analysis, and robustness evaluation.*