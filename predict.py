import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os



# 1. Load the model
model = tf.keras.models.load_model('plant_disease_model.keras')

# 2. Fix the Class Count Check
model_classes_count = model.output_shape[-1] # This is the corrected line
print(f"System Check: Model is looking for {model_classes_count} classes.")

# 3. Standard PlantVillage Labels
class_names = [
    'Pepper__bell___Bacterial_spot', 
    'Pepper__bell___healthy', 
    'Potato___Early_blight', 
    'Potato___Late_blight', 
    'Potato___healthy', 
    'Tomato_Bacterial_spot', 
    'Tomato_Early_blight', 
    'Tomato_Late_blight', 
    'Tomato_Leaf_Mold', 
    'Tomato_Septoria_leaf_spot', 
    'Tomato_Spider_mites_Two-spotted_spider_mite', 
    'Tomato__Target_Spot', 
    'Tomato__Tomato_Yellow_Leaf_Curl_Virus', 
    'Tomato__Tomato_mosaic_virus', 
    'Tomato_healthy'
]

def preprocess_image(image):
    # Convert to RGB
    img = np.array(image.convert('RGB'))
    
    # 1. Resize
    img = cv2.resize(img, (224, 224))
    
    # 2. Denoising (Removes 'grainy' pixels from mobile cameras)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    
    # 3. Normalization (Matches the 0-1 scale used in training)
    img_array = np.expand_dims(img, axis=0) / 255.0
    return img_array


def predict_leaf(image_path):
    if not os.path.exists(image_path):
        print(f"Error: File not found at {image_path}")
        return

    img = cv2.imread(image_path)
    if img is None:
        print("Error: Image could not be read.")
        return
        
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224)) 
    img_array = np.expand_dims(img_resized, axis=0) / 255.0
    
    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    confidence = 100 * np.max(predictions[0])
    
    if predicted_index < len(class_names):
        result = class_names[predicted_index]
        print(f"\nSUCCESS! \nPrediction: {result} \nConfidence: {confidence:.2f}%")
        
        plt.imshow(img_rgb)
        plt.title(f"{result} ({confidence:.2f}%)")
        plt.axis('off')
        plt.show()
    else:
        print(f"Index Error: Predicted {predicted_index} but only {len(class_names)} names provided.")




# Run with your specific test image
predict_leaf('')