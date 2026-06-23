import gradio as gr
import numpy as np
import tensorflow as tf

MODEL_PATH = 'waste_model.h5'
print("Loading AI Model for UI...")
model = tf.keras.models.load_model(MODEL_PATH)

CLASS_LABELS = [
    "aluminum_soda_cans",
    "cardboard_boxes",
    "glass_food_jars",
    "plastic_trash_bags",
    "plastic_water_bottles"
]

def classify_waste(input_img):
    if input_img is None:
        return "Please upload an image."
        
    img = tf.image.resize(input_img, (224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array, verbose=0)[0]
    
    return {CLASS_LABELS[i]: float(predictions[i]) for i in range(len(CLASS_LABELS))}

demo = gr.Interface(
    fn=classify_waste,
    inputs=gr.Image(label="Upload Waste Image"),
    outputs=gr.Label(num_top_classes=3, label="Predictions"),
    title="♻️ Smart Waste Classifier",
    description="Upload a photo of your waste item (can, box, jar, bag, or bottle) to see how the AI classifies it!",
    examples=[
        ["test/aluminum_soda_cans/Image_1.png"],
        ["test/cardboard_boxes/Image_1.png"]
    ],
    theme="soft"
)

if __name__ == "__main__":
    demo.launch()