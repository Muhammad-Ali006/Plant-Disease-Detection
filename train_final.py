import tensorflow as tf
import os
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =====================================================================
# 1. C-DRIVE PROTECTION
# =====================================================================
temp_dir = "D:/tf_temp"
cache_dir = "D:/keras_cache"

for folder in [temp_dir, cache_dir]:
    if not os.path.exists(folder):
        os.makedirs(folder)

os.environ['TMP'] = temp_dir
os.environ['TEMP'] = temp_dir
os.environ['KERAS_HOME'] = cache_dir

print(f"Workspace redirected to D: Drive. C: Drive is safe.")

# =====================================================================
# 2. THE CORRECT PATH (Directly to the dataset folder)
# =====================================================================
DATASET_PATH = r'D:\Plant Disease Detection\dataset'

# =====================================================================
# 3. LOAD THE BRAIN (MODEL)
# =====================================================================
try:
    from build_model import model
    print(" Model brain imported successfully.")
except ImportError:
    print(" ERROR: Could not find build_model.py. Make sure it is in the same folder.")
    exit()

# =====================================================================
# 4. FINE-TUNING LOGIC (THE CONFIDENCE BOOSTER)
# =====================================================================
base_model = None
for layer in model.layers:
    if 'mobilenet' in layer.name.lower():
        base_model = layer
        break

if base_model:
    base_model.trainable = True
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    print(" Fine-tuning enabled: Last 20 layers unfrozen.")
else:
    print(" Warning: Could not find MobileNet base layer.")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5), 
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# =====================================================================
# 5. DATA AUGMENTATION + VALIDATION SPLIT
# =====================================================================
# We use validation_split=0.2 because you don't have a separate 'val' folder
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2  # Sets aside 20% of data for testing
)

print(" Loading images and splitting into Training and Validation sets...")

train_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='training'     # This is the 80% for training
)

val_generator = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'   # This is the 20% for testing
)

# =====================================================================
# 6. START TRAINING
# =====================================================================
EPOCHS = 10 

print(f"\n Starting Training on {train_generator.samples} images...")
print(f" Validating on {val_generator.samples} images...")

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

# =====================================================================
# 7. SAVE
# =====================================================================
model.save("plant_disease_model.keras")

# Save the training history data to a file
import pandas as pd
history_df = pd.DataFrame(history.history)
history_df.to_csv("training_history.csv", index=False)
print("Training history saved as training_history.csv")


print("\n SUCCESS: The optimized model is saved as plant_disease_model.keras!")