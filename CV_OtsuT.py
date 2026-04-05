from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# --- Ask user for image path ---
img_path = input("Enter the path to your image: ")

# --- Load image and convert to grayscale ---
img = Image.open(img_path).convert("L")
img_array = np.array(img)

# --- Compute histogram ---
hist, bins = np.histogram(img_array.flatten(), bins=256, range=(0, 256))

# --- Normalize histogram ---
hist_norm = hist / hist.sum()

# --- Compute cumulative sums and means ---
cum_sum = np.cumsum(hist_norm)
cum_mean = np.cumsum(hist_norm * np.arange(256))
global_mean = cum_mean[-1]

# --- Compute Otsu's between-class variance ---
between_class_variance = (global_mean * cum_sum - cum_mean)**2 / (cum_sum * (1 - cum_sum) + 1e-8)

# --- Otsu threshold is the index of max variance ---
otsu_threshold = np.argmax(between_class_variance)

print("Otsu Threshold:", otsu_threshold)

# --- Apply segmentation ---
segmented = (img_array > otsu_threshold) * 255

# --- Display results ---
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.title("Original (Grayscale)")
plt.imshow(img_array, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Histogram")
plt.plot(hist)
plt.axvline(otsu_threshold, color='red', linestyle='--')
plt.text(otsu_threshold + 5, max(hist)*0.9, f"T={otsu_threshold}", color='red')
plt.xlabel("Pixel Value")
plt.ylabel("Frequency")

plt.subplot(1, 3, 3)
plt.title("Segmented (Otsu)")
plt.imshow(segmented, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()