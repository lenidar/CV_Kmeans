from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

# --- Ask user for image path ---
img_path = input("Enter the path to your image: ")

# --- Load and convert to grayscale ---
img = Image.open(img_path).convert("L")
img_array = np.array(img)

# --- Display image and let user click a seed point ---
plt.imshow(img_array, cmap="gray")
plt.title("Click a seed point for region growing")
seed = plt.ginput(1)[0]  # returns (x, y)
plt.close()

seed_x, seed_y = int(seed[0]), int(seed[1])
seed_value = img_array[seed_y, seed_x]

# --- Region growing parameters ---
threshold = 10  # allowable intensity difference
visited = np.zeros_like(img_array, dtype=bool)
region = np.zeros_like(img_array)

# --- Queue for BFS flood fill ---
queue = deque()
queue.append((seed_y, seed_x))
visited[seed_y, seed_x] = True

# --- 4-neighbor directions ---
neighbors = [(-1,0), (1,0), (0,-1), (0,1)]

# --- Region growing loop ---
while queue:
    y, x = queue.popleft()
    region[y, x] = 255  # mark region pixel

    for dy, dx in neighbors:
        ny, nx = y + dy, x + dx

        # bounds check
        if 0 <= ny < img_array.shape[0] and 0 <= nx < img_array.shape[1]:
            if not visited[ny, nx]:
                if abs(int(img_array[ny, nx]) - int(seed_value)) < threshold:
                    queue.append((ny, nx))
                visited[ny, nx] = True

# --- Display results ---
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.title("Original")
plt.imshow(img_array, cmap="gray")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.title("Region Grown")
plt.imshow(region, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()