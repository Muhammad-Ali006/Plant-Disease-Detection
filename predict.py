import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt

# 1. Load the model you trained
model = tf.keras.models.load_model('plant_disease_model.keras')

# 2. Define the classes (Adjust these to match your dataset categories)
class_names = ['Healthy', 'Powdery Mildew', 'Rust', 'Blight'] 

def predict_leaf(image_path):
    # Load and resize the image to match what the model expects
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224)) # MobileNetV2 uses 224x224
    
    # Preprocess the image
    img_array = np.expand_dims(img_resized, axis=0) / 255.0
    
    # Make prediction
    predictions = model.predict(img_array)
    score = tf.nn.softmax(predictions[0])
    
    result = class_names[np.argmax(score)]
    confidence = 100 * np.max(score)
    
    print(f"Prediction: {result} ({confidence:.2f}% confidence)")
    
    # Show the image
    plt.imshow(img_rgb)
    plt.title(f"{result} - {confidence:.2f}%")
    plt.axis('off')
    plt.show()

# 3. RUN IT (Replace with a real path to a test image on your D drive)
predict_leaf('D:/test_images/leaf_sample.jpg')