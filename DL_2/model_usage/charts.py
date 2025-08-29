


import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')  # Ensure headless backend


def plot_accuracy(history, name):
    path_folder = "/model_usage/Charts/"
    print("plotting")


    plt.figure(figsize=(12, 8))

    # Plot accuracy
    plt.plot(history['accuracy'], label='Train Accuracy', linestyle='-', color='blue')
    plt.plot(history['val_accuracy'], label='Validation Accuracy', linestyle='--', color='blue')

    # Plot loss
    plt.plot(history['loss'], label='Train Loss', linestyle='-', color='orange')
    plt.plot(history['val_loss'], label='Validation Loss', linestyle='--', color='orange')

    # Add titles and labels
    plt.title('Training and Validation Metrics')
    plt.xlabel('Epochs')
    plt.ylabel('Metric Value')
    plt.legend()
    plt.grid(True)

    # Save the plot
    save_path = f"{path_folder}{name}_all_metrics.png"
    plt.savefig(save_path)
    plt.close()
    print(f"Saved all metrics plot to {save_path}")









