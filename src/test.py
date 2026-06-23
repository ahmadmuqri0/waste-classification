import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image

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
            
    except Exception as e:
        print(f"Error processing {img_path}: {e}")

TEST_DIR = 'test'

if os.path.exists(TEST_DIR):
    print(f"\nScanning '{TEST_DIR}' directory for images...\n")
    for root, dirs, files in os.walk(TEST_DIR):
        for file in files:
            # Check for common image extensions
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                full_image_path = os.path.join(root, file)
                predict_waste(full_image_path)
else:
    print(f"Error: Directory '{TEST_DIR}' not found.")