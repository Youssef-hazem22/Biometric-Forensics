import os
import cv2

BASE_PATH = "dataset/fingerprint/SOCOFing"

def extract_features(image_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Could not load: {image_path}")

    orb = cv2.ORB_create(nfeatures=500)

    keypoints, descriptors = orb.detectAndCompute(image, None)

    return keypoints, descriptors


def compare_fingerprints(image1, image2):
    kp1, des1 = extract_features(image1)
    kp2, des2 = extract_features(image2)

    if des1 is None or des2 is None:
        return 0, len(kp1), len(kp2)

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    matches = matcher.match(des1, des2)

    matches = sorted(matches, key=lambda match: match.distance)

    good_matches = [
        match for match in matches
        if match.distance < 60
    ]

    return len(good_matches), len(kp1), len(kp2)


genuine_real = os.path.join(
    BASE_PATH, "Real/100__M_Right_index_finger.BMP"
)

genuine_altered = os.path.join(
    BASE_PATH,
    "Altered/Altered-Easy/100__M_Right_index_finger_CR.BMP"
)

impostor = os.path.join(
    BASE_PATH, "Real/101__M_Right_index_finger.BMP"
)

genuine_matches, kp1, kp2 = compare_fingerprints(
    genuine_real, genuine_altered
)

impostor_matches, kp3, kp4 = compare_fingerprints(
    genuine_real, impostor
)

print("Genuine Match")
print("Keypoints:", kp1, kp2)
print("Good Matches:", genuine_matches)

print("\nImpostor Match")
print("Keypoints:", kp3, kp4)
print("Good Matches:", impostor_matches)