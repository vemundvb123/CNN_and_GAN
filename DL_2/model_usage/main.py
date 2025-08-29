

from Dataset.Dataset import include_stable_data ,get_dataset, minimize_data_in_training_batches, do_nes_preprocessing, apply_augmentation



from scipy.stats import ttest_rel




from model import get_model, use_model

from Dataset.Dataset import include_fake_data_in_each_batch, generate_augmented_images









# import dataset
(x_train, y_train), (x_test, y_test) = get_dataset()

# minimize the amount of images in training, for faster training. Used during tuning
"""
new_size_in_batch = 1000 # max is 5000
x_train, y_train, x_test, y_test = minimize_data_in_training_batches(new_size_in_batch,(x_train, y_train), (x_test, y_test))
"""

# including fake images (images generated from the training dataset, using a GAN), amount of fake images per batch
"""
fake_images_to_include = 1000
# x_train, y_train = include_fake_data_in_each_batch( (x_train, y_train) , fake_images_to_include)
"""

# to apply image augmentation
"""
amount_of_augmented_images_to_generate_per_image = 2
x_train, y_train = apply_augmentation(x_train, y_train, amount_of_augmented_images_to_generate_per_image)
"""

# include an amount of stable diffusion images per batch
"""
stable_diff_images_to_include = 400
# x_train, y_train = include_stable_data( (x_train, y_train) , 400)
"""


# normalizing, converting classes to categorical
x_train, y_train, x_test, y_test = do_nes_preprocessing(x_train, y_train, x_test, y_test)


values = ["..."]


print(f"x_train: {x_train}, y_train: {y_train}, x_test: {x_test}, y_test: {y_test}")



# Initialize variables
tried_values = {}
itr = 1  # Number of runs

# Store individual test accuracies for t-test
test_accuracies = {value: [] for value in values}

for value in values:
    for i in range(itr):
        print(f"Running: {itr} / {i+1}")
        model = get_model(value)
        use_model(model, x_train, y_train, x_test, y_test, value, value)

"""
        test_accuracies[value].append(acc)  # Collect individual test accuracies
        tried_values.setdefault(value, {"train_acc": [], "val_acc": []})
        tried_values[value]["train_acc"].append(train_acc)
        tried_values[value]["val_acc"].append(val_acc)


    mean_test_acc = sum(test_accuracies[value]) / itr
    mean_train_acc = sum(tried_values[value]["train_acc"]) / itr
    mean_val_acc = sum(tried_values[value]["val_acc"]) / itr

    print(
        f"{value}, mean train acc: {mean_train_acc:.2f}, "
        f"mean test acc: {mean_test_acc:.2f}, mean val acc: {mean_val_acc:.2f}"
    )



# Perform paired t-test
t_stat, p_value = ttest_rel(test_accuracies[values[0]], test_accuracies[values[1]])

print(f"Paired t-test results between {values}:")
print(f"t-statistic: {t_stat:.2f}, p-value: {p_value:.4f}")

# Interpret p-value
alpha = 0.05
if p_value < alpha:
    print(f"The difference in means is statistically significant (p < {alpha}).")
else:
    print(f"The difference in means is not statistically significant (p >= {alpha}).")
"""













