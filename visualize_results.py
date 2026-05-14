import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

# 1. Load the data we saved
try:
    history = pd.read_csv("training_history.csv")
    print(" Training data loaded successfully.")
except FileNotFoundError:
    print(" ERROR: training_history.csv not found. Run your training script first!")
    exit()

# 2. GET "EVERYTHING" ABOUT THE MODEL
# This prints the architecture, total parameters, and layers to the terminal
model = tf.keras.models.load_model('plant_disease_model.keras')
print("\n--- MODEL ARCHITECTURE SUMMARY ---")
model.summary()

# 3. GRAPHICAL VISUALIZATION
plt.figure(figsize=(12, 5))

# --- Plot 1: Accuracy ---
plt.subplot(1, 2, 1)
plt.plot(history['accuracy'], label='Training Accuracy', color='#2ecc71', linewidth=2)
plt.plot(history['val_accuracy'], label='Validation Accuracy', color='#e74c3c', linestyle='--')
plt.title('Model Accuracy per Epoch')
plt.xlabel('Epochs')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.grid(True, alpha=0.3)

# --- Plot 2: Loss ---
plt.subplot(1, 2, 2)
plt.plot(history['loss'], label='Training Loss', color='#3498db', linewidth=2)
plt.plot(history['val_loss'], label='Validation Loss', color='#f1c40f', linestyle='--')
plt.title('Model Loss per Epoch')
plt.xlabel('Epochs')
plt.ylabel('Error Rate')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# 4. FINAL STATS
final_acc = history['val_accuracy'].iloc[-1] * 100
print(f"\n--- FINAL PERFORMANCE ---")
print(f"Final Validation Accuracy: {final_acc:.2f}%")
print(f"Total Epochs Run: {len(history)}")