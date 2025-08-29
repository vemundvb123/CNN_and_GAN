
from Dataset.Dataset import get_dataset
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

from tensorflow.keras.layers import RandomContrast, RandomFlip, RandomRotation, Rescaling


import keras
from keras import layers
import keras_tuner






def do_nes_preprocessing(x_train, y_train, x_test, y_test):
    # Normalize pixel values to be between 0 and 1
    x_train, x_test = x_train / 255.0, x_test / 255.0

    # One-hot encode the labels (CIFAR-10 has 10 classes)
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    return x_train, y_train, x_test, y_test

# x_train, y_train, x_test, y_test = get_dataset()
# x_train, y_train, x_test, y_test = do_nes_preprocessing(x_train, y_train, x_test, y_test)





def build_model(hp):
    model = keras.Sequential()
    model.add(layers.Flatten())
    model.add(
        layers.Dense(
            # Tune number of units.
            units=hp.Int("units", min_value=32, max_value=512, step=32),
            # Tune the activation function to use.
            activation=hp.Choice("activation", ["relu", "tanh"]),
        )
    )
    # Tune whether to use dropout.
    if hp.Boolean("dropout"):
        model.add(layers.Dropout(rate=0.25))
    model.add(layers.Dense(10, activation="softmax"))
    # Define the optimizer learning rate as a hyperparameter.
    learning_rate = hp.Float("lr", min_value=1e-4, max_value=1e-2, sampling="log")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model







"""
Framgang for tuning:
bruker minmax scaling
begrenser treningsdata


bruk av test, train og val?
starter med å optimalisere nettverk struktur
så learning rate og mini-batch
vekter?
så aktivasjonsfunksjoner
så optimalisererer
bruker early stopping
skjekker om i lokal optima



"""











