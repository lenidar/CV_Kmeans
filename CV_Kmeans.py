from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# --- Ask user for image path ---
img_path = input("Enter the path to your image: ")

# --- Load and convert to grayscale ---
#img = Image.open(img_path).convert("L")
img = Image.open(img_path)
img_array = np.array(img)

# --- Flatten image into a list of pixel intensities ---
pixels = img_array.reshape(-1, 1)

# --- Apply K-means with K = 2 ---
kmeans = KMeans(n_clusters=10, n_init=10)
kmeans.fit(pixels)

# --- Get cluster labels and reshape back to image ---
labels = kmeans.labels_.reshape(img_array.shape)

# --- Determine which cluster is foreground ---
# Foreground = cluster with higher mean intensity
cluster_means = [pixels[labels.flatten() == i].mean() for i in range(2)]
foreground_cluster = np.argmax(cluster_means)

# --- Create binary mask ---
binary_segment = (labels == foreground_cluster) * 255

# --- Display results ---
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.title("Original (Grayscale)")
plt.imshow(img_array, cmap="gray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("K-Means Segmented (Binary)")
plt.imshow(binary_segment, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()