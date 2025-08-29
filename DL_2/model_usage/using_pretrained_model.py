

from Dataset.Dataset import include_stable_data ,get_dataset, minimize_data_in_training_batches, do_nes_preprocessing, apply_augmentation

from tensorflow.keras.models import load_model
from sklearn.metrics import f1_score, accuracy_score, precision_score, confusion_matrix
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Switch to a non-GUI backend
import matplotlib.pyplot as plt
from sklearn.utils import resample
from scipy.stats import norm



path = "path/to/model" # loading a model
model = load_model(path)






(x_train, y_train), (x_test, y_test) = get_dataset() # get dataset
x_train, y_train, x_test, y_test = do_nes_preprocessing(x_train, y_train, x_test, y_test) # normalizing and converting to categorically


# ============== accuracy ===================

results = model.evaluate(x_test, y_test, batch_size=64)


# ============== F1 ===================

# Generate predictions on the test set
y_pred_prob = model.predict(x_test, batch_size=64)  # Predict probabilities
y_pred = np.argmax(y_pred_prob, axis=1)             # Convert probabilities to class labels

# If y_test is one-hot encoded, convert it back to class labels
if len(y_test.shape) > 1 and y_test.shape[1] > 1:
    y_test = np.argmax(y_test, axis=1)

# Calculate the F1 score
f1 = f1_score(y_test, y_pred, average="weighted")  # Use 'weighted' to handle class imbalance
print(f"Weighted F1 Score: {f1}")


# ============== precision ===================
precision = precision_score(y_test, y_pred, average="weighted")  # Use 'weighted' for multi-class
print(f"Weighted Precision: {precision}")



# ============== confusion matrix ===================

conf_matrix = confusion_matrix(y_test, y_pred)

# For multi-class, you can sum up across all classes to compute TP, TN, FP, FN
TP = np.diag(conf_matrix)  # True Positives for each class
FP = np.sum(conf_matrix, axis=0) - TP  # False Positives for each class
FN = np.sum(conf_matrix, axis=1) - TP  # False Negatives for each class
TN = np.sum(conf_matrix) - (TP + FP + FN)  # True Negatives for each class

# Calculate totals for percentages
total_predictions = np.sum(conf_matrix)
TP_percent = np.sum(TP) / total_predictions * 100
FP_percent = np.sum(FP) / total_predictions * 100
FN_percent = np.sum(FN) / total_predictions * 100
TN_percent = np.sum(TN) / total_predictions * 100

# Print the results
print(f"True Positives (TP): {TP_percent:.2f}%")
print(f"False Positives (FP): {FP_percent:.2f}%")
print(f"False Negatives (FN): {FN_percent:.2f}%")
print(f"True Negatives (TN): {TN_percent:.2f}%")



# ============== confidence intervall ===================


# Predict on the test set

# Function to calculate the error ratio for a bootstrapped sample
def bootstrap_error_rate(x_test, y_test, model, n_iterations=100):
    error_rates = []
    for _ in range(n_iterations):
        # Resample the test set with replacement
        x_resampled, y_resampled = resample(x_test, y_test, n_samples=len(x_test))

        # Get model predictions on the bootstrapped sample
        y_resampled_pred = model.predict(x_resampled)
        y_resampled_pred_classes = np.argmax(y_resampled_pred, axis=1)

        # Calculate the error rate for this sample
        error_rate_resampled = 1 - accuracy_score(y_resampled, y_resampled_pred_classes)
        error_rates.append(error_rate_resampled)

    return np.array(error_rates)

# Perform bootstrapping to generate error rates
n_iterations = 10  # You can adjust the number of iterations
bootstrap_error_rates = bootstrap_error_rate(x_test, y_test, model, n_iterations)

# Calculate 95% confidence interval for the error ratio
lower_bound = np.percentile(bootstrap_error_rates, 2.5)
upper_bound = np.percentile(bootstrap_error_rates, 97.5)

# Plotting
plt.figure(figsize=(10, 6))

# Plot the histogram of bootstrapped error rates
plt.hist(bootstrap_error_rates, bins=50, density=True, alpha=0.6, color='g', label='Bootstrapped Error Rates')

# Overlay a normal distribution curve based on the bootstrapped error rates mean and std
mu, std = np.mean(bootstrap_error_rates), np.std(bootstrap_error_rates)
xmin, xmax = plt.xlim()
x = np.linspace(xmin, xmax, 100)
p = norm.pdf(x, mu, std)
plt.plot(x, p, 'k', linewidth=2, label='Normal Distribution Fit')

# Mark the confidence interval with vertical lines
plt.axvline(lower_bound, color='r', linestyle='--', label=f'2.5% Percentile: {lower_bound:.4f}')
plt.axvline(upper_bound, color='r', linestyle='--', label=f'97.5% Percentile: {upper_bound:.4f}')

# Add labels and title
plt.title('Bootstrap Distribution of Error Rates with 95% Confidence Interval')
plt.xlabel('Error Rate')
plt.ylabel('Density')
plt.legend(loc='upper right')

# Show the plot
name = "confidence_intervall.png"
save_path = "/model_usage/Charts"
plt.savefig(f"{save_path}/{name}")

# Print the results
print(f"Error Rate: {1 - accuracy_score(y_test, model.predict(x_test)):.4f}")
print(f"95% Confidence Interval for Error Rate: ({lower_bound:.4f}, {upper_bound:.4f})")











