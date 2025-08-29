

from tensorflow.keras.models import load_model

import numpy as np

from scipy.stats import mode

from Dataset.Dataset import get_dataset, minimize_data_in_training_batches, do_nes_preprocessing

import tensorflow as tf
from tensorflow.keras.layers import average






folder = "/home/vemund/Dokumenter/koding/DL_2/model_usage/saved_models/"


file_names = [
    "16 model",
    "32 model",
    "128 model",
    "128 model",
    "64 model",

]


models = []


for filename in file_names:
    path = folder + filename
    model = load_model(path)
    models.append(model)


from sklearn.model_selection import train_test_split

(x_train, y_train), (x_test, y_test) = get_dataset()
# x_train, y_train, x_test, y_test = minimize_data_in_training_batches(1000,(x_train, y_train), (x_test, y_test))
x_train, y_train, x_test, y_test = do_nes_preprocessing(x_train, y_train, x_test, y_test)
x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.1, random_state=42)


import random
import string
def generate_random_string(length=10):
    # Choosing random characters from letters and digits
    characters = string.ascii_letters + string.digits
    return ''.join(random.choice(characters) for i in range(length))


models=[]

nums = ["a", "b", "c", "d"]

for path, num in zip(file_names, nums):
    print(path)
    print(num)
    print()

    modelTemp=load_model(folder + path) # load model
    modelTemp._name=num # change name to be unique
    models.append(modelTemp)



from keras.models import Model
from tensorflow.keras.layers import Input



def ensembleModels(models, model_input):
    # collect outputs of models in a list
    yModels = [model(model_input) for model in models]  # averaging outputs
    yAvg = average(yModels)  # build model from same input and avg output
    modelEns = Model(inputs=model_input, outputs=yAvg, name='ensemble')

    return modelEns



model_input = Input(shape=models[0].input_shape[1:]) # c*h*w
modelEns = ensembleModels(models, model_input)
model.summary()

path = "saved_models/ensamble"
modelEns.save("saved_models/ensamble")

modelEns=load_model(path)
modelEns.summary()
y_pred=modelEns.predict(x_test)

# Step 2: If the model outputs probabilities, convert to class labels
# (For multi-class classification problems)
if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
    y_pred = np.argmax(y_pred, axis=1)  # Get the class with the highest probability

# Step 3: If y_test is one-hot encoded, convert it to class labels as well
if len(y_test.shape) > 1 and y_test.shape[1] > 1:
    y_test = np.argmax(y_test, axis=1)  # Convert one-hot to class labels

# Step 4: Calculate accuracy
accuracy = np.mean(y_pred == y_test)  # Compare predictions to true labels

print(f"Accuracy: {accuracy:.4f}")


# Step 1: Get model predictions on the training set
y_pred_train = modelEns.predict(x_train)

# Step 2: If the model outputs probabilities, convert to class labels
if len(y_pred_train.shape) > 1 and y_pred_train.shape[1] > 1:
    y_pred_train = np.argmax(y_pred_train, axis=1)  # Get the class with the highest probability

# Step 3: If y_train is one-hot encoded, convert it to class labels as well
if len(y_train.shape) > 1 and y_train.shape[1] > 1:
    y_train = np.argmax(y_train, axis=1)  # Convert one-hot to class labels

# Step 4: Calculate accuracy on the training set
accuracy_train = np.mean(y_pred_train == y_train)  # Compare predictions to true labels

print(f"Training Accuracy: {accuracy_train:.4f}")



print("=============HERSANN====================")








(x_train, y_train), (x_test, y_test) = get_dataset()
x_train, y_train, x_test, y_test = minimize_data_in_training_batches(1000,(x_train, y_train), (x_test, y_test))
x_train, y_train, x_test, y_test = do_nes_preprocessing(x_train, y_train, x_test, y_test)
x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.1, random_state=42)



new_models = []
print_results = []
for model in models:
    history = model.fit(
        x_train, y_train,
        batch_size=32, epochs=10,
        validation_data=(x_val, y_val)
    )
    final_train_accuracy = history.history['accuracy'][-1]
    final_val_accuracy = history.history['val_accuracy'][-1]

    test_loss, test_acc = model.evaluate(x_test, y_test)

    result = f"{final_train_accuracy}, {final_val_accuracy}, {test_acc}"
    print_results.append(result)

print("RESULTS")
for result in print_results:
    print(result)



