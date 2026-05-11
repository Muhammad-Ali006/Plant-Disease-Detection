import tensorflow as tf
from tensorflow.keras import layers, models

# 1. We need the number of classes from your dataset
# Based on your last output, this should be 15
num_classes = 15 

# 2. Load the "Base Brain" (MobileNetV2)
# We exclude the top layer because we want to add our own "Plant Expert" layer
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

# 3. Freeze the base model
# This ensures we don't destroy the knowledge it already has
base_model.trainable = False

# 4. Build the final model
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(), # Reduces data size to speed up training
    layers.Dropout(0.2),             # Prevents the model from "memorizing" images (Overfitting)
    layers.Dense(num_classes, activation='softmax') # The final decision layer
])

# 5. Compile the model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 6. Show the structure
model.summary()

print("\n Step 4 Complete: The Model Architecture is ready!")