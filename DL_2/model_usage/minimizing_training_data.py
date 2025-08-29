
from Dataset.Dataset import get_dataset, minimize_data_in_training_batches, do_nes_preprocessing
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam


from sklearn.model_selection import train_test_split

import time




def get_model():
    # Step 2: Define the CNN model
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(10, activation='softmax')  # Output layer for 10 classes
    ])
    return model


def use_model(model, x_train, y_train, x_test, y_test):
    start_time = time.time()

    x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.1, random_state=42)
    model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(x_train, y_train, epochs=10, batch_size=64, validation_data=(x_val, y_val))

    test_loss, test_acc = model.evaluate(x_test, y_test)

    end_time = time.time()
    print(f"time taken: {end_time - start_time}")

    return test_acc, test_loss









(x_train, y_train), (x_test, y_test) = get_dataset()
x_train, y_train, x_test, y_test = minimize_data_in_training_batches(2000,(x_train, y_train), (x_test, y_test))

x_train, y_train, x_test, y_test = do_nes_preprocessing(x_train, y_train, x_test, y_test)
model = get_model()
acc, loss = use_model(model, x_train, y_train, x_test, y_test)



print(f"length train: {x_train.shape}, {y_train.shape}")
print(f"length test: {x_test.shape}, {y_test.shape}")
print(f"result: {acc}, {loss}")










