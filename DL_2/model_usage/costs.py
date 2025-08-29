from Dataset.Dataset import include_stable_data, get_dataset, minimize_data_in_training_batches, do_nes_preprocessing, apply_augmentation
from tensorflow.keras.models import load_model
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Switch to a non-GUI backend
import matplotlib.pyplot as plt

# Load dataset and preprocess
(x_train, y_train), (x_test, y_test) = get_dataset()
x_train, y_train, x_test, y_test = do_nes_preprocessing(x_train, y_train, x_test, y_test)

# Initialize the chart saving path
save_path = "/model_usage/Charts"
name = "costs.png"

# Initialize the weights for the different models
weights = [0.1, 0.3, 0.8]

# Paths for the saved models
paths = [
    "/home/vemund/Dokumenter/koding/DL_2/model_usage/saved_models/final_model_64_batches_weight_1_1",
    "/home/vemund/Dokumenter/koding/DL_2/model_usage/saved_models/final_model_64_batches_weight_1_2",
    "/home/vemund/Dokumenter/koding/DL_2/model_usage/saved_models/final_model_64_batches_weight_1_3"
]

# Store confusion matrix values (TP, TN, FP, FN) for label 0
tp_list = []
tn_list = []
fp_list = []
fn_list = []

# Loop through each model with a different weight
for i, weight in enumerate(weights, start=0):
    # Load model
    model = load_model(paths[i])
    y_pred_prob = model.predict(x_test, batch_size=64)  # Predict probabilities
    y_pred = np.argmax(y_pred_prob, axis=1)  # Get class predictions

    # Convert y_test to labels if one-hot encoded
    if len(y_test.shape) > 1 and y_test.shape[1] > 1:
        y_test = np.argmax(y_test, axis=1)

    # Generate confusion matrix
    conf_matrix = confusion_matrix(y_test, y_pred)

    # For label 0, extract TP, TN, FP, FN
    TP = conf_matrix[0, 0]  # True Positives for label 0
    FP = np.sum(conf_matrix[:, 0]) - TP  # False Positives for label 0
    FN = np.sum(conf_matrix[0, :]) - TP  # False Negatives for label 0
    TN = np.sum(conf_matrix) - (TP + FP + FN)  # True Negatives for label 0

    # Calculate percentages for TP, TN, FP, FN for label 0
    total_predictions = np.sum(conf_matrix)
    TP_percent = TP / total_predictions * 100
    FP_percent = FP / total_predictions * 100
    FN_percent = FN / total_predictions * 100
    TN_percent = TN / total_predictions * 100

    # Append the values to the respective lists
    tp_list.append(TP_percent)
    tn_list.append(TN_percent)
    fp_list.append(FP_percent)
    fn_list.append(FN_percent)

# Plot the results for label 0
plt.figure(figsize=(10, 6))

# Plot TP, TN, FP, FN against the weights for label 0
plt.plot(weights, tp_list, label="True Positives (TP) - Label 0", marker='o')
plt.plot(weights, tn_list, label="True Negatives (TN) - Label 0", marker='o')
plt.plot(weights, fp_list, label="False Positives (FP) - Label 0", marker='o')
plt.plot(weights, fn_list, label="False Negatives (FN) - Label 0", marker='o')

# Customize plot
plt.title("Confusion Matrix Metrics for Label 0 vs. Weights")
plt.xlabel("Weight")
plt.ylabel("Percentage (%)")
plt.legend()

# Save the chart
plt.savefig(f"{save_path}/{name}")
