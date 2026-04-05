from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

# --- Ask user for image path ---
img_path = input("Enter the path to your image: ")

# --- Load and convert to grayscale ---
img = Image.open(img_path).convert("L")
img_array = np.array(img)

# --- Compute histogram ---
hist, bins = np.histogram(img_array.flatten(), bins=256, range=(0, 256))
hist_norm = hist / hist.sum()

# --- Cumulative sums and means ---
cum_sum = np.cumsum(hist_norm)
cum_mean = np.cumsum(hist_norm * np.arange(256))
global_mean = cum_mean[-1]

# --- Otsu threshold ---
between_class_variance = (global_mean * cum_sum - cum_mean)**2 / (cum_sum * (1 - cum_sum) + 1e-8)
otsu_threshold = np.argmax(between_class_variance)

print("Otsu Threshold:", otsu_threshold)

# --- Create a binary mask using Otsu ---
binary_mask = img_array > otsu_threshold

# --- Choose a seed point automatically ---
# Pick the brightest pixel in the foreground mask
foreground_pixels = np.argwhere(binary_mask)

if len(foreground_pixels) == 0:
    raise ValueError("No foreground pixels found. Try another image.")

seed_y, seed_x = foreground_pixels[len(foreground_pixels)//2]  # middle pixel of foreground
seed_value = img_array[seed_y, seed_x]

print(f"Seed point: ({seed_x}, {seed_y})")

# --- Region growing parameters ---
threshold = 10  # intensity similarity
visited = np.zeros_like(img_array, dtype=bool)
region = np.zeros_like(img_array)

queue = deque()
queue.append((seed_y, seed_x))
visited[seed_y, seed_x] = True

# --- 4-neighbor connectivity ---
neighbors = [(-1,0), (1,0), (0,-1), (0,1)]

# --- Region growing loop ---
while queue:
    y, x = queue.popleft()
    region[y, x] = 255

    for dy, dx in neighbors:
        ny, nx = y + dy, x + dx

        if 0 <= ny < img_array.shape[0] and 0 <= nx < img_array.shape[1]:
            if not visited[ny, nx]:
                if abs(int(img_array[ny, nx]) - int(seed_value)) < threshold:
                    queue.append((ny, nx))
                visited[ny, nx] = True

# --- Display results ---
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.title("Original")
plt.imshow(img_array, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.title("Otsu Mask")
plt.imshow(binary_mask, cmap="gray")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.title("Region Grown")
plt.imshow(region, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()