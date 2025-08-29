





import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from PIL import Image



# Step 1: Load the CIFAR-10 dataset
(x_train, y_train), (x_test, y_test) = cifar10.load_data()

# Step 2: Filter out images that represent 'plane' (class 0)
images = {}


# Extract plane images from both the training and test sets
for i in range(len(y_train)):
    label = y_train[i][0]
    if label not in images:
        images[ label ] = []

    images[ label ].append(x_train[i])



# Step 3: Convert the images to a format that can be saved and save them
output_folder = "images"
os.makedirs(output_folder, exist_ok=True)

# Loop through the extracted plane images and save them
for label, images in images.items():
    folder = f"{output_folder}/{label}"
    if not os.path.exists(folder):
        os.makedirs(folder)
    for idx, img in enumerate(images):
        img = Image.fromarray(img)  # Convert numpy array to PIL image
        img_resized = img.resize((544, 544), Image.LANCZOS)
        img.save(os.path.join(folder, f"{label}_{idx+1}.png"))

print("saved images")








