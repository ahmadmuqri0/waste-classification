import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

MODEL_PATH = 'waste_model.h5'
print("Loading trained AI model...")
model = tf.keras.models.load_model(MODEL_PATH)

CLASS_LABELS = [
    "aluminum_soda_cans",
    "cardboard_boxes",
    "glass_food_jars",
    "plastic_trash_bags",
    "plastic_water_bottles"
]

def predict_waste(img_path):
    """Runs a single prediction and returns the predicted class index.
    Returns None if the image could not be processed."""
    try:
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array, verbose=0)

        predicted_class_idx = np.argmax(predictions[0])
        predicted_label = CLASS_LABELS[predicted_class_idx]
        confidence_score = predictions[0][predicted_class_idx] * 100

        print(f"\n--------------------------------------------------")
        print(f"[RESULT] File: {img_path}")
        print(f"Predicted: {predicted_label} ({confidence_score:.2f}% Confidence)")

        print("Breakdown:")
        for label, prob in zip(CLASS_LABELS, predictions[0]):
            print(f" - {label}: {prob*100:.2f}%")

        return predicted_class_idx

    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return None

TEST_DIR = 'test'

# Lists to store true labels and predicted labels for the whole test set
y_true = []
y_pred = []

if os.path.exists(TEST_DIR):
    print(f"\nScanning '{TEST_DIR}' directory for images...\n")

    # os.walk gives us the subfolder name for each image, which is used
    # as the ground-truth label (e.g. test/cardboard_boxes/img1.png -> "cardboard_boxes")
    for root, dirs, files in os.walk(TEST_DIR):
        # Skip the top-level TEST_DIR itself (has no class label)
        if root == TEST_DIR:
            continue

        true_label = os.path.basename(root)
        if true_label not in CLASS_LABELS:
            continue  # skip any unexpected folders
        true_idx = CLASS_LABELS.index(true_label)

        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                full_image_path = os.path.join(root, file)
                predicted_idx = predict_waste(full_image_path)

                if predicted_idx is not None:
                    y_true.append(true_idx)
                    y_pred.append(predicted_idx)

    # ---------------------------------------------------------
    # PERFORMANCE METRICS: accuracy, precision, recall, F1-score
    # ---------------------------------------------------------
    if len(y_true) > 0:
        print("\nGenerating performance metrics...")

        print("\n" + "=" * 60)
        print("DETAILED CLASSIFICATION REPORT")
        print("=" * 60)
        report = classification_report(
            y_true, y_pred, target_names=CLASS_LABELS, digits=2
        )
        print(report)
        print("=" * 60)

        # Also save the report to a text file for the paper/appendix
        with open('classification_report.txt', 'w') as f:
            f.write("DETAILED CLASSIFICATION REPORT\n")
            f.write("=" * 60 + "\n")
            f.write(report)
        print("Classification report saved as 'classification_report.txt'!")

        # ---------------------------------------------------------
        # CONFUSION MATRIX VISUALIZATION
        # ---------------------------------------------------------
        print("\nGenerating confusion matrix...")
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(9, 7))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=CLASS_LABELS,
            yticklabels=CLASS_LABELS
        )
        plt.title('Confusion Matrix - Waste Classification')
        plt.xlabel('Predicted Class')
        plt.ylabel('True Class (Actual Labels)')
        plt.xticks(rotation=30, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=200)
        plt.close()
        print("Confusion Matrix successfully saved as 'confusion_matrix.png'!")

    else:
        print("No images were successfully processed, so no metrics could be generated.")

else:
    print(f"Error: Directory '{TEST_DIR}' not found.")