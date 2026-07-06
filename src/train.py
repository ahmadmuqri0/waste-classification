import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
import matplotlib.pyplot as plt

DATA_DIR = 'datasets' 

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 100

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

print("Loading Training Data...")
train_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

print("Loading Validation Data...")
val_generator = train_datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

NUM_CLASSES = train_generator.num_classes
print(f"\nSuccessfully loaded {NUM_CLASSES} classes: {list(train_generator.class_indices.keys())}\n")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3), 
    include_top=False, 
    weights='imagenet'
)
base_model.trainable = False 

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(NUM_CLASSES, activation='softmax')(x) 

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Starting training script...")
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator
)

model.save('waste_model.h5')
print("\nModel saved successfully as 'waste_model.h5'!")

# ---------------------------------------------------------
# PLOT TRAINING ACCURACY & LOSS CURVES
# ---------------------------------------------------------
print("\nGenerating accuracy and loss graphs...")

epochs_range = range(1, len(history.history['accuracy']) + 1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy subplot
ax1.plot(epochs_range, history.history['accuracy'], marker='o', markersize=3,
         color='teal', label='Training Accuracy')
ax1.plot(epochs_range, history.history['val_accuracy'], marker='x', markersize=4,
         color='coral', label='Validation Accuracy')
ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
ax1.set_xlabel('Epochs')
ax1.set_ylabel('Accuracy')
ax1.legend(loc='lower right')
ax1.grid(True, linestyle='--', alpha=0.5)

# Loss subplot
ax2.plot(epochs_range, history.history['loss'], marker='o', markersize=3,
         color='teal', label='Training Loss')
ax2.plot(epochs_range, history.history['val_loss'], marker='x', markersize=4,
         color='coral', label='Validation Loss')
ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
ax2.set_xlabel('Epochs')
ax2.set_ylabel('Loss')
ax2.legend(loc='upper right')
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('training_history.png', dpi=200)
plt.close()
print("Accuracy and loss graphs saved as 'training_history.png'!")