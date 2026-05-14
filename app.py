import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image


import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
from fpdf import FPDF       # <--- MUST HAVE THIS
from datetime import datetime
import os


import pandas as pd

from utils import generate_pdf_report
#==================================================================


#==================================================================
# For Telling users about what classes data classes model is trained on

# --- Dataset Information Section ---
with st.expander("About the Training Dataset"):
    st.write("For best results, please upload images belonging to these specific categories:")
    
    # Create a dictionary of your data
    dataset_info = {
        "Plant / Disease": [
            "Pepper Bell: Bacterial Spot", "Pepper Bell: Healthy",
            "Potato: Early Blight", "Potato: Healthy", "Potato: Late Blight",
            "Tomato: Bacterial Spot", "Tomato: Early Blight", "Tomato: Healthy",
            "Tomato: Late Blight", "Tomato: Leaf Mold", "Tomato: Septoria Leaf Spot",
            "Tomato: Spider Mites", "Tomato: Target Spot", "Tomato: Mosaic Virus",
            "Tomato: Yellow Leaf Curl Virus"
        ],
        "Training Images": [914, 1478, 1000, 152, 1000, 2127, 1000, 1591, 1909, 952, 1771, 1676, 1404, 373, 3209]
    }
    
    df_dataset = pd.DataFrame(dataset_info)
    
    # Show a Bar Chart of the distribution
    st.bar_chart(df_dataset.set_index("Plant / Disease"))
    
    # Show the raw table
    st.table(df_dataset)

#==================================================================
# Feature - 

# ==========================================
# SECTION 2: THE BRAINS (KNOWLEDGE BASE)
# ==========================================

REMEDIES = {
    "Pepper__bell___Bacterial_spot": {
        "Advice": "Remove infected plants. Use copper-based bactericides.",
        "Prevention": "Use disease-free seeds and rotate crops every 2 years."
    },
    "Pepper__bell___healthy": {
        "Advice": "No treatment needed. Your pepper plant is healthy!",
        "Prevention": "Maintain consistent watering and use balanced fertilizer."
    },
    "Potato___Early_blight": {
        "Advice": "Apply fungicides containing chlorothalonil or copper.",
        "Prevention": "Avoid overhead irrigation and remove old plant debris."
    },
    "Potato___healthy": {
        "Advice": "Your potato plant is looking great!",
        "Prevention": "Keep soil hilled around plants and monitor for beetles."
    },
    "Potato___Late_blight": {
        "Advice": "Eliminate infected plants immediately. Use targeted fungicides.",
        "Prevention": "Plant resistant varieties and ensure good soil drainage."
    },
    "Tomato_Bacterial_spot": {
        "Advice": "Apply copper fungicides. Avoid working with plants when wet.",
        "Prevention": "Practice 3-year crop rotation and use treated seeds."
    },
    "Tomato_Early_blight": {
        "Advice": "Prune lower leaves. Apply organic neem oil or fungicides.",
        "Prevention": "Mulch the base of the plant to prevent soil splash."
    },
    "Tomato_healthy": {
        "Advice": "Perfect! Your tomato plant is in excellent health.",
        "Prevention": "Continue regular pruning for airflow and sun exposure."
    },
    "Tomato_Late_Blight": {
        "Advice": "Very dangerous. Destroy infected plants. Apply specialized fungicides.",
        "Prevention": "Plant in sunny locations and avoid crowded spacing."
    },
    "Tomato_Leaf_Mold": {
        "Advice": "Increase ventilation. Apply calcium-based sprays if needed.",
        "Prevention": "Keep humidity low in greenhouses and use drip irrigation."
    },
    "Tomato_Septoria_leaf_spot": {
        "Advice": "Remove infected leaves. Use mancozeb or copper sprays.",
        "Prevention": "Keep leaves dry and control weeds around the garden."
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "Advice": "Spray leaves with strong water stream or insecticidal soap.",
        "Prevention": "Keep plants well-hydrated; mites love dusty, dry leaves."
    },
    "Tomato__Target_Spot": {
        "Advice": "Use fungicides. Improve air circulation within the canopy.",
        "Prevention": "Clean all garden tools and remove plant waste after harvest."
    },
    "Tomato__Tomato_mosaic_virus": {
        "Advice": "No cure. Remove and burn the plant immediately to save others.",
        "Prevention": "Wash hands after handling tobacco and control aphids."
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "Advice": "Use silver-colored mulch. Control whitefly populations.",
        "Prevention": "Use protective netting for young plants."
    }
}




# --- NEW: Model History Section ---
st.sidebar.title(" Project Analytics")

if st.sidebar.checkbox("Show Training History"):
    st.header("Model Training History")
    
    try:
        # Load the CSV we saved in train_final.py
        history_df = pd.read_csv("training_history.csv")
        
        # Create two tabs for a clean look
        tab1, tab2 = st.tabs(["📈 Accuracy", "📉 Loss"])
        
        with tab1:
            st.subheader("Training vs Validation Accuracy")
            # Streamlit's built-in line chart
            st.line_chart(history_df[['accuracy', 'val_accuracy']])
            st.write("This shows how well the model learned. If the lines are close together, the model is well-balanced!")

        with tab2:
            st.subheader("Training vs Validation Loss")
            st.line_chart(history_df[['loss', 'val_loss']])
            st.write("Lower loss means fewer mistakes. We want to see these lines going down over time.")

    except FileNotFoundError:
        st.error("Training history file not found. Make sure 'training_history.csv' is in the project folder.")



# 1. Load the model once (cached for speed)
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model('plant_disease_model.keras')

model = load_my_model()



    # --- DISEASE INFORMATION LINKS ---
DISEASE_INFO_LINKS = {
    "Pepper__bell___Bacterial_spot": "https://en.wikipedia.org/wiki/Bacterial_leaf_spot",
    "Pepper__bell___healthy": "https://www.almanac.com/plant/bell-peppers",
    "Potato___Early_blight": "https://en.wikipedia.org/wiki/Alternaria_solani",
    "Potato___healthy": "https://www.almanac.com/plant/potatoes",
    "Potato___Late_blight": "https://en.wikipedia.org/wiki/Phytophthora_infestans",
    "Tomato_Bacterial_spot": "https://en.wikipedia.org/wiki/Bacterial_leaf_spot",
    "Tomato_Early_blight": "https://en.wikipedia.org/wiki/Alternaria_solani",
    "Tomato_healthy": "https://www.almanac.com/plant/tomatoes",
    "Tomato_Late_blight": "https://en.wikipedia.org/wiki/Phytophthora_infestans",
    "Tomato_Leaf_Mold": "https://en.wikipedia.org/wiki/Passalora_fulva",
    "Tomato_Septoria_leaf_spot": "https://en.wikipedia.org/wiki/Septoria_lycopersici",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "https://en.wikipedia.org/wiki/Tetranychus_urticae",
    "Tomato__Target_Spot": "https://extension.umn.edu/diseases/target-spot-tomato",
    "Tomato__Tomato_mosaic_virus": "https://en.wikipedia.org/wiki/Tomato_mosaic_virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "https://en.wikipedia.org/wiki/Tomato_yellow_leaf_curl_virus"
}



# 2. Your 15-Class List
class_names = [
    'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy', 
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 
    'Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_Late_blight', 
    'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot', 
    'Tomato_Spider_mites_Two-spotted_spider_mite', 'Tomato__Target_Spot', 
    'Tomato__Tomato_Yellow_Leaf_Curl_Virus', 'Tomato__Tomato_mosaic_virus', 
    'Tomato_healthy'
]

# 3. Streamlit UI
st.title("🌿 Plant Disease Detection System")
st.write("Upload an image of a leaf, and the AI will detect the disease.")


# 1. HELPER FUNCTION (The Security Guard)
def is_leaf(image):
    # Convert PIL image to OpenCV format
    img = np.array(image.convert('RGB'))
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    
    # Define ranges for green (healthy) and brown/yellow (diseased/dried)
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([90, 255, 255])
    lower_brown = np.array([10, 50, 50])
    upper_brown = np.array([30, 255, 255])
    
    # Create masks and combine
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)
    full_mask = cv2.bitwise_or(mask_green, mask_brown)
    
    # Calculate percentage of leaf-colored pixels
    score = (np.sum(full_mask > 0) / (hsv.shape[0] * hsv.shape[1])) * 100
    return score

# 2. USER UPLOADS IMAGE
uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # A. Display the uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image.', use_container_width=True)
    
    # B. --- LEAF CHECK SECTION ---
    leaf_score = is_leaf(image)
    
    if leaf_score < 20: # Threshold for organic matter
        st.error(f" Image Rejected: This does not look like a leaf.")
        st.info(f"Organic Matter Score: {leaf_score:.1f}% (Minimum required: 20%)")
        st.stop() # Stops the rest of the code from running
    
    # C. --- ANALYSIS & PREPROCESSING ---
    st.success(f"Leaf Detected ({leaf_score:.1f}% coverage). Analyzing health...")
    
    # Preprocessing
    img = np.array(image.convert('RGB'))
    img = cv2.resize(img, (224, 224))
    img_array = np.expand_dims(img, axis=0) / 255.0

    # Prediction
    with st.spinner('AI is thinking...'):
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions[0])
        confidence = 100 * np.max(predictions[0])
        result = class_names[predicted_index]
        clean_name = result.replace('_', ' ') # Prettier name for display

    # D. --- DISPLAY FINAL RESULTS ---
    st.divider()
    st.header(f"Diagnosis: {clean_name}")
    
    # Confidence Info in columns for better layout
    col1, col2 = st.columns([1, 2])
    with col1:
        st.write(f"**AI Confidence:** {confidence:.2f}%")
    with col2:
        st.progress(int(confidence))
    
    # E. --- HYPERLINK & REMEDY INFO ---
    if result in DISEASE_INFO_LINKS:
        link = DISEASE_INFO_LINKS[result]
        st.markdown(f" **Read more:** [Detailed info about {clean_name}]({link})")

    st.write("---") # Visual separator

 