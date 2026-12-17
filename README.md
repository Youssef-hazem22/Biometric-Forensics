# Biometric Forensics: Face and Fingerprint Recognition

A biometric forensic analysis project that investigates the performance and robustness of Face Recognition and Fingerprint Recognition systems under different image degradation conditions.

The project evaluates how image noise, blur, and fingerprint alterations affect biometric identification and verification, with a primary focus on **Identification Error Rate** and **Half Total Error Rate (HTER)**.

---

## Project Overview

Biometric recognition systems are widely used for identity verification and identification. However, their performance can decrease when input images are noisy, blurred, or altered.

This project implements and evaluates two biometric recognition approaches:

- **Face Recognition** using the Labeled Faces in the Wild (LFW) dataset.
- **Fingerprint Recognition** using the SOCOFing dataset.

The main research question is:

> Which biometric recognition system is more robust against image degradation, based on its error rate?

---

## Objectives

- Implement Face Recognition and Fingerprint Recognition systems.
- Evaluate identification and verification performance.
- Investigate the impact of different image degradation techniques.
- Analyze the effect of fingerprint alterations.
- Calculate and compare biometric error metrics.
- Visualize experimental results using charts.
- Identify the strengths and limitations of each biometric modality.

---

## Project Pipeline

The project consists of two main processing pipelines: Face Recognition and Fingerprint Recognition. Both systems undergo data preparation, feature extraction, identification, verification, and robustness experiments.

### Overall Pipeline

```mermaid
flowchart TD
    A["Biometric Forensics Project"]

    A --> B["Face Recognition"]
    A --> C["Fingerprint Recognition"]

    B --> D["LFW Dataset"]
    C --> E["SOCOFing Dataset"]

    D --> F["Data Preparation"]
    E --> G["Data Preparation"]

    F --> H["Feature Extraction"]
    G --> I["Feature Extraction"]

    H --> J["Face Embeddings"]
    I --> K["Fingerprint Features"]

    J --> L["Identification"]
    J --> M["Verification"]

    K --> N["Identification"]
    K --> O["Verification"]

    L --> P["Noise Experiments"]
    M --> P

    N --> Q["Noise Experiments"]
    O --> Q

    Q --> R["Fingerprint Alteration Experiments"]

    P --> S["Results Analysis"]
    R --> S

    S --> T["Final Comparison"]
    T --> U["CSV Reports and Visualization Charts"]
```

### Pipeline Stages

1. **Data Preparation:** Load and organize the biometric datasets and prepare enrollment and testing samples.
2. **Feature Extraction:** Convert biometric images into numerical feature representations.
3. **Identification:** Determine the identity of an unknown biometric sample.
4. **Verification:** Determine whether two biometric samples belong to the same person.
5. **Noise Experiments:** Evaluate system performance under different image degradation conditions.
6. **Fingerprint Alteration Experiments:** Investigate the impact of synthetic fingerprint alterations.
7. **Results Analysis:** Calculate performance metrics and analyze experimental outcomes.
8. **Final Comparison:** Combine results from both systems and generate comparison tables and charts.

---

## Technologies and Libraries

- Python
- OpenCV
- DeepFace
- ArcFace
- ORB (Oriented FAST and Rotated BRIEF)
- NumPy