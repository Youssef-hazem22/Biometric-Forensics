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
    A(["Biometric Forensics"])

    subgraph FACE["Face Recognition"]
        direction TB
        B1[("LFW Dataset")] --> B2["Data Preparation"]
        B2 --> B3["Feature Extraction<br/>Face Embeddings"]
        B3 --> B4["Identification & Verification"]
        B4 --> B5["Noise & Blur Tests"]
    end

    subgraph FINGER["Fingerprint Recognition"]
        direction TB
        C1[("SOCOFing Dataset")] --> C2["Data Preparation"]
        C2 --> C3["Feature Extraction<br/>Fingerprint Features"]
        C3 --> C4["Identification & Verification"]
        C4 --> C5["Noise & Blur Tests"]
        C4 --> C6["Alteration Tests"]
    end

    A --> B1
    A --> C1

    B5 --> R["Results Analysis<br/>Identification Error Rate · HTER"]
    C5 --> R
    C6 --> R

    R --> S["Final Comparison"]
    S --> T(["CSV Reports & Charts"])

    classDef face fill:#e8f1fb,stroke:#4a7fb5,color:#1a1a1a
    classDef finger fill:#eaf5ec,stroke:#4f9464,color:#1a1a1a
    classDef shared fill:#f2f2f2,stroke:#777,color:#1a1a1a

    class B1,B2,B3,B4,B5 face
    class C1,C2,C3,C4,C5,C6 finger
    class A,R,S,T shared

    style FACE fill:none,stroke:#4a7fb5
    style FINGER fill:none,stroke:#4f9464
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