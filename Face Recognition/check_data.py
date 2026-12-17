import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_lfw_people

lfw = fetch_lfw_people(
    data_home="D:/uni/Biometric-Forensics/dataset",
    min_faces_per_person=20,
    color=True
)

print("Total Images:", len(lfw.images))
print("Total People:", len(lfw.target_names))

unique, counts = np.unique(lfw.target, return_counts=True)

print("\nImages per Person:")

for person_id, count in zip(unique, counts):
    print(f"{lfw.target_names[person_id]}: {count}")

fig, axes = plt.subplots(2, 4, figsize=(12, 6))

for i, ax in enumerate(axes.flat):
    ax.imshow(lfw.images[i])
    ax.set_title(lfw.target_names[lfw.target[i]])
    ax.axis("off")

plt.tight_layout()
plt.show()
plt.figure(figsize=(15, 6))

unique, counts = np.unique(lfw.target, return_counts=True)

plt.bar(
    lfw.target_names[unique],
    counts
)

plt.xlabel("Person")
plt.ylabel("Number of Images")
plt.title("Images Distribution per Person")

plt.xticks(rotation=90)

plt.tight_layout()
plt.show()