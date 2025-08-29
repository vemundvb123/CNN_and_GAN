
import pickle
from tensorflow.keras.utils import to_categorical


from tensorflow.keras.datasets import cifar10

import numpy as np

from keras.preprocessing.image import ImageDataGenerator
from tensorflow.python.ops.gen_image_ops import random_crop

import tensorflow as tf




import  time

from xgboost import train


def random_crop(image, target_height, target_width):
    # Randomly crop the image to the target size
    image = tf.image.random_crop(image, size=[target_height, target_width, 3])
    return image

# Define a standardization function (e.g., normalizing the image)
def standardize(image):
    # Standardize the image (you can also use image / 255.0 for scaling to [0, 1])
    image = tf.cast(image, tf.float32)  # Ensure the image is float
    image = image / 255.0    # Normalize to [-1, 1]
    return image





def apply_augmentation(x_train, y_train, num_augmentations=1):
    datagen = ImageDataGenerator(
        rotation_range=30,
        horizontal_flip=True,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1
    )

    # Create an empty list to store augmented images
    augmented_images = []
    augmented_labels = []

    # Apply augmentations to each image in x_train
    for i in range(x_train.shape[0]):
        # Reshape the image to (1, height, width, channels)
        image = np.expand_dims(x_train[i], axis=0)  # (1, height, width, channels)

        # Fit the data generator on the image (to apply augmentations)
        for j in range(num_augmentations):
            # Apply the augmentation and fetch the augmented image
            for augmented_batch in datagen.flow(image, batch_size=1):
                augmented_images.append(augmented_batch[0].astype(np.uint8))
                augmented_labels.append(y_train[i])  # Append the corresponding label
                break

    # Convert the augmented image list back to a numpy array
    augmented_images = np.array(augmented_images)
    augmented_labels = np.array(augmented_labels)

    # Now, augmented_images contains the augmented versions of x_train
    # and augmented_labels contains the corresponding labels (y_train)

    # Optionally, you can concatenate augmented data with the original data:
    x_train_augmented = np.concatenate([x_train, augmented_images], axis=0)
    y_train_augmented = np.concatenate([y_train, augmented_labels], axis=0)

    print(f'Original x_train shape: {x_train.shape}')
    print(f'Augmented x_train shape: {x_train_augmented.shape}')
    return x_train_augmented, y_train_augmented























def random_flip(image, label):
    # Flip the image randomly horizontally or vertically
    if np.random.rand() > 0.5:
        image = tf.image.flip_left_right(image)
    if np.random.rand() > 0.5:
        image = tf.image.flip_up_down(image)
    return image, label

def random_rotation(image, label, max_angle=15):
    # Random rotation of the image
    angle = np.random.uniform(-max_angle, max_angle)  # Random angle between -max_angle and max_angle
    image = tf.image.rot90(image, k=np.random.randint(4))  # Random 90-degree rotation
    return image, label


def random_shift(image, label, max_shift=0.1):
    # Random shifting of the image
    height, width, _ = image.shape
    max_height_shift = int(max_shift * height)
    max_width_shift = int(max_shift * width)

    shift_y = np.random.randint(-max_height_shift, max_height_shift)
    shift_x = np.random.randint(-max_width_shift, max_width_shift)

    # Apply rolling transformation to shift the image
    image = tf.roll(image, shift=[shift_y, shift_x], axis=[0, 1])

    return image, label


def random_zoom(image, label, zoom_range=(0.8, 1.2)):
    # Random zoom
    zoom_factor = np.random.uniform(zoom_range[0], zoom_range[1])
    height, width, _ = image.shape
    new_height, new_width = int(height * zoom_factor), int(width * zoom_factor)
    image = tf.image.resize(image, (new_height, new_width))
    return image, label

def apply_random_augmentation(image, label):
    # Apply all augmentations randomly and return the image and label
    image, label = random_flip(image, label)
    image, label = random_rotation(image, label)
    image, label = random_shift(image, label)
    image, label = random_zoom(image, label)
    return image, label

def generate_augmented_images(images, labels, num_augmented_images_per_image=5):
    augmented_images = []
    augmented_labels = []

    # Generate augmented images for each original image
    for image, label in zip(images, labels):
        for _ in range(num_augmented_images_per_image):
            augmented_image, augmented_label = apply_random_augmentation(image, label)
            augmented_images.append(augmented_image)
            augmented_labels.append(augmented_label)

    # Convert lists to numpy arrays
    augmented_images = np.array(augmented_images)
    augmented_labels = np.array(augmented_labels)



    # Combine original and augmented data

    print(images.shape)
    print(augmented_images.shape)

    print()
    print(labels.shape)
    print(augmented_labels.shape)

    combined_images = np.concatenate((images, augmented_images), axis=0)
    combined_labels = np.concatenate((labels, augmented_labels), axis=0)

    # Shuffle the combined dataset
    indices = np.arange(combined_images.shape[0])
    np.random.shuffle(indices)

    # Shuffle images and labels based on the shuffled indices
    shuffled_images = combined_images[indices]
    shuffled_labels = combined_labels[indices]

    return shuffled_images, shuffled_labels














import os
import cv2

def get_dataset():
    # (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    return cifar10.load_data()


import os
import numpy as np
import cv2







def include_stable_data(train_data, max_to_include_of_each_label):
    folder_path = "/home/vemund/Dokumenter/koding/DL_2/ArtificialImageGeneration/stable_images"
    new_images = []
    new_labels = []
    for label_name in os.listdir(folder_path):
        j = 0
        label_folder = os.path.join(folder_path, label_name)
        if not os.path.isdir(label_folder):
            continue

        for img_name in os.listdir(label_folder):
            if j == max_to_include_of_each_label:
                 break
            j += 1
            img_path = os.path.join(label_folder, img_name)

            img = cv2.imread(img_path)
            img = img.astype('float32') / 255.0

            new_images.append(img)
            new_labels.append( int(label_name) )

    new_images = np.array(new_images)
    new_labels = np.array(new_labels)
    new_labels = new_labels.reshape(-1, 1)


    if train_data[0].shape[1:] == new_images.shape[1:]:
        augmented_images = np.concatenate((train_data[0], new_images), axis=0)
        augmented_labels = np.concatenate((train_data[1], new_labels), axis=0)
    else:
        raise ValueError("Shape mismatch between train_data[0] and new_images.")

    shuffled_indices = np.random.permutation(augmented_images.shape[0])
    augmented_images = augmented_images[shuffled_indices]
    augmented_labels = augmented_labels[shuffled_indices]


    return augmented_images, augmented_labels






def include_fake_data_in_each_batch(train_data, max_to_include):
    folder_path = "/home/vemund/Dokumenter/koding/DL_2/ArtificialImageGeneration/fake_images"

    new_images = []
    new_labels = []

    for label_name in os.listdir(folder_path):
        j = 0

        label_folder = os.path.join(folder_path, label_name)
        if not os.path.isdir(label_folder):
            continue


        for img_name in os.listdir(label_folder):
            if j == max_to_include:
                 break
            j += 1


            if j % 100 == 0:  # Log progress every 100 images
                print(f"Processed {j} images...")

            img_path = os.path.join(label_folder, img_name)

            img = cv2.imread(img_path)
            img = cv2.resize(img, (32, 32))
            img = img.astype('float32') / 255.0

            new_images.append(img)
            new_labels.append( int(label_name) )



    new_images = np.array(new_images)
    new_labels = np.array(new_labels)
    new_labels = new_labels.reshape(-1, 1)

    print(train_data[1].shape)
    print(new_labels.shape)
    print(f"train_data[0].shape: {train_data[0].shape}, new_images.shape: {new_images.shape}")

    if train_data[0].shape[1:] == new_images.shape[1:]:
        augmented_images = np.concatenate((train_data[0], new_images), axis=0)
        augmented_labels = np.concatenate((train_data[1], new_labels), axis=0)
    else:
        raise ValueError("Shape mismatch between train_data[0] and new_images.")

    shuffled_indices = np.random.permutation(augmented_images.shape[0])
    augmented_images = augmented_images[shuffled_indices]
    augmented_labels = augmented_labels[shuffled_indices]

    print(augmented_images.shape)
    print(augmented_labels.shape)

    return augmented_images, augmented_labels







def get_cifar10_label_index(label_name):
    """Map label name to corresponding CIFAR-10 label index."""
    label_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    return label_names.index(label_name)








def minimize_data_in_training_batches(new_size_in_batch, train, test):

    (x_train, y_train) = train
    (x_test, y_test) = test


    # We will create a new training set with only 4000 images per class
    x_train_new = []
    y_train_new = []

    # Loop through each class (0-9)
    for class_id in range(10):
        # Find all the indices of images belonging to the current class



        class_indices = np.where(y_train == class_id)[0]

        # Select only the first 4000 images from this class
        selected_indices = class_indices[:new_size_in_batch]

        # Add the selected images and labels to the new training set
        x_train_new.append(x_train[selected_indices])
        y_train_new.append(y_train[selected_indices])

    # Stack the new training images and labels
    x_train_new = np.vstack(x_train_new)
    y_train_new = np.vstack(y_train_new)

    return x_train_new, y_train_new, x_test, y_test






# normalizing and converting to categorically
def do_nes_preprocessing(x_train, y_train, x_test, y_test):
    # Normalize pixel values to be between 0 and 1
    x_train, x_test = x_train / 255.0, x_test / 255.0

    # One-hot encode the labels (CIFAR-10 has 10 classes)
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    return x_train, y_train, x_test, y_test






