import os
from collections import Counter

DATASET_PATH = "dataset/fingerprint/SOCOFing"

folders = {
    "Real": "Real",
    "Altered-Easy": "Altered/Altered-Easy",
    "Altered-Medium": "Altered/Altered-Medium",
    "Altered-Hard": "Altered/Altered-Hard"
}

for category, folder in folders.items():
    folder_path = os.path.join(DATASET_PATH, folder)

    files = [
        file for file in os.listdir(folder_path)
        if file.lower().endswith(".bmp")
    ]

    subjects = set()
    fingers = Counter()

    for file in files:
        parts = file.replace(".BMP", "").split("__")

        subject_id = parts[0]
        fingerprint_info = parts[1].split("_")

        subjects.add(subject_id)

        finger_name = "_".join(fingerprint_info[2:])

        fingers[finger_name] += 1

    print(f"\n{category}")
    print("-" * 40)
    print("Total Images:", len(files))
    print("Unique Subjects:", len(subjects))
    print("Finger Types:", len(fingers))
    print("Finger Distribution:", dict(fingers))