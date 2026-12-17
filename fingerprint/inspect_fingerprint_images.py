import os
import cv2

BASE_PATH = "dataset/fingerprint/SOCOFing"

samples = [
    "Real/100__M_Right_index_finger.BMP",
    "Altered/Altered-Easy/100__M_Right_index_finger_CR.BMP",
    "Altered/Altered-Medium/100__M_Right_index_finger_CR.BMP",
    "Altered/Altered-Hard/100__M_Right_index_finger_CR.BMP"
]

for sample in samples:
    image_path = os.path.join(BASE_PATH, sample)

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    print(f"\nImage: {sample}")

    if image is None:
        print("Could not load image")
        continue

    print("Dimensions:", image.shape)
    print("Data Type:", image.dtype)
    print("Minimum Pixel Value:", image.min())
    print("Maximum Pixel Value:", image.max())