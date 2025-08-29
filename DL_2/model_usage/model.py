

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import  Input ,Activation ,Conv2D, MaxPooling2D, Add, Flatten, Dense, BatchNormalization, ReLU
from tensorflow.keras.optimizers import Adam, SGD


from tensorflow.python.keras.layers import Dropout


from tensorflow.keras.callbacks import Callback
import numpy as np

from charts import plot_accuracy




# Step decay function
def step_decay(epoch):
    initial_momentum = 0.9
    drop = 0.5
    epochs_drop = 5  # Decrease momentum every 5 epochs
    momentum = initial_momentum * np.power(drop, np.floor(epoch / epochs_drop))
    return momentum

# Callback to update momentum
class StepDecayMomentum(Callback):
    def __init__(self, schedule):
        super(StepDecayMomentum, self).__init__()
        self.schedule = schedule

    def on_epoch_begin(self, epoch, logs=None):
        momentum = self.schedule(epoch)
        print(f"Epoch {epoch+1}: Setting momentum to {momentum:.4f}")
        self.model.optimizer.beta_1 = momentum  # Update beta_1 for Adam







# Cosine annealing function
def cosine_annealing_momentum(epoch, total_epochs=10):
    initial_momentum = 0.95
    final_momentum = 0.85
    momentum = final_momentum + 0.5 * (initial_momentum - final_momentum) * (1 + np.cos(np.pi * epoch / total_epochs))
    return momentum

# Callback to update momentum
class CosineAnnealingMomentum(Callback):
    def __init__(self, total_epochs):
        super(CosineAnnealingMomentum, self).__init__()
        self.total_epochs = total_epochs

    def on_epoch_begin(self, epoch, logs=None):
        momentum = cosine_annealing_momentum(epoch, self.total_epochs)
        print(f"Epoch {epoch+1}: Setting momentum to {momentum:.4f}")
        self.model.optimizer.beta_1 = momentum  # Update beta_1 for Adam



from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def generate_class_weights(num_classes, first_class_weight):
    """
    Generate a class weight dictionary for 10 classes where the first class has a specified weight,
    and the remaining weight is distributed equally among the other classes.
    """
    assert 0 < first_class_weight < 1, "The first class weight must be between 0 and 1."
    remaining_weight = 1 - first_class_weight
    other_class_weight = remaining_weight / (num_classes - 1)
    return {0: first_class_weight, **{i: other_class_weight for i in range(1, num_classes)}}



def use_model(model, x_train, y_train, x_test, y_test, name, value):


    lr_list = [0.001, 0.001, 0.002, 0.001, 0.001]
    batch_size_list = [16, 32, 128, 128, 64]

    num_splits = 5
    # x_train_splits = np.array_split(x_train, num_splits)
    #y_train_splits = np.array_split(y_train, num_splits)

    results = []



    # lr = lr_list[i]

    print(f"x_train: {x_train.shape}, y_train: {y_train.shape}, x_test: {x_test.shape}, y_test: {y_test.shape}")

    x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.1, random_state=42)
    # datagen = apply_augmentation(x_train)



    num_classes = 10
    first_class_weights = [0.8] # 0.1, 0.3, 0.8..... tok vekk 0.25, siden den alt har kjørt
    class_weight_dicts = [generate_class_weights(num_classes, w1) for w1 in first_class_weights]

    print("amount " + str(len(class_weight_dicts)))
    print(class_weight_dicts)
    idx = 2
    i = 0
    while True:
        if i == len(first_class_weights):
            break
        weights = class_weight_dicts[i]
        i+=1
        idx+=1
        print(f"Class weight dictionary {idx}: {weights}")


        datagen = ImageDataGenerator(
            rotation_range=90, # endra fra 30,
            horizontal_flip=True,
            width_shift_range=0.1,
            height_shift_range=0.1
            # zoom_range=0.1
        )



        model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

        history = model.fit(
            datagen.flow(x_train, y_train, batch_size=64),  # Use generator for x_train and y_train
            # steps_per_epoch=len(x_train) // 64,  # model_usage per epoch
            epochs=35,
            validation_data=(x_val, y_val),  # Validation data remains unchanged
            # callbacks=[CosineAnnealingMomentum(total_epochs=10)]
            class_weight=weights

        )
        final_train_accuracy = history.history['accuracy'][-1]
        final_val_accuracy = history.history['val_accuracy'][-1]

        test_loss, test_acc = model.evaluate(x_test, y_test)

        name = f"final_model_64_batches_weight_1_{idx}" # +1 fordi skipper 0.25

        print("saving model")

        model.save(f"saved_models/{name}", save_format="tf")

        print("to plot")

        plot_accuracy(history.history, name)

        print("plotted")


    # return test_acc, test_loss, final_train_accuracy, final_val_accuracy


def convolutional_block(input_tensor, first_filters, second_filters):
    x = Conv2D(first_filters, (3, 3), padding='same')(input_tensor)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    x = Conv2D(second_filters, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    x = MaxPooling2D((2, 2), padding='same')(x)
    x = Dropout(0.25)(x)

    return x


# Define the identity block
def identity_block(input_tensor, first_filters, second_filters):
    # First Convolutional Layer

    x = Conv2D(first_filters, (3, 3), padding='same')(input_tensor)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    # Second Convolutional Layer
    x = Conv2D(second_filters, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)


    # Add the input tensor (skip connection)
    x = Add()([x, input_tensor])
    x = Activation('relu')(x)

    return x




# Define the main model function
def get_model(value):
    input_layer = Input(shape=(32, 32, 3))

    # Initial Conv Layer
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(input_layer)
    x = BatchNormalization()(x)



    x = convolutional_block(x, first_filters=64, second_filters=64)
    x = identity_block(x, first_filters=64, second_filters=64)  # Add ID Block after the convolutional blocks
    x = MaxPooling2D((2, 2), padding='same')(x)
    x = Dropout(0.25)(x)

    x = convolutional_block(x, first_filters=64, second_filters=64)
    x = identity_block(x, first_filters=64, second_filters=64)  # Add ID Block after the convolutional blocks
    x = MaxPooling2D((2, 2), padding='same')(x)
    x = Dropout(0.25)(x)

    x = convolutional_block(x, first_filters=64, second_filters=64)
    x = identity_block(x, first_filters=64, second_filters=64)  # Add ID Block after the convolutional blocks
    x = MaxPooling2D((2, 2), padding='same')(x)
    x = Dropout(0.25)(x)


    # Flatten and Dense layers for classification
    x = Flatten()(x)
    x = Dense(520, activation='relu')(x)
    x = Dropout(0.2)(x)
    output_layer = Dense(10, activation='softmax')(x)

    # Build the model
    model = Model(inputs=input_layer, outputs=output_layer)


    return model




