import tensorflow as tf
from build_model import model  # This imports the brain you just built
from load_data import train_ds, val_ds  # This imports your 20k images

# 1. Define how long the model should "study"
# We'll start with 5 Epochs (5 full rounds of looking at all images)
EPOCHS = 5

# 2. Start the Training
print(".\venv\Scripts\activate Starting Training... This may take a few minutes.")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# 3. Save the trained brain so we never have to train it again
model.save("plant_disease_model.keras")

print("\n Step 5 Complete: The model is now 'Smart' and saved as plant_disease_model.keras!")