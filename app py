import streamlit as st
import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from transformers import BlipProcessor, BlipForConditionalGeneration

# Page configuration
st.set_page_config(
    page_title="AI Vision Hub",
    page_icon="👁️",
    layout="wide"
)

# ---------------------------------------------------------
# Cached Resource Loaders (To prevent reloading models on every run)
# ---------------------------------------------------------
@st.cache_resource
def load_yolo_model():
    # Load the standard nano YOLOv8 model
    return YOLO("yolov8n.pt")

@st.cache_resource
def load_blip_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
    return processor, model, device

# ---------------------------------------------------------
# UI Layout
# ---------------------------------------------------------
st.title("👁️ AI Vision: Object Detection & Image Captioning")
st.write("Upload an image to detect objects in real-time or generate an AI description of the scene.")

# Sidebar for controls
st.sidebar.header("⚙️ Configuration")
uploaded_file = st.sidebar.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

# Settings for YOLO
st.sidebar.subheader("🎯 YOLOv8 Detection Settings")
conf_threshold = st.sidebar.slider("Confidence Threshold", min_value=0.1, max_value=1.0, value=0.60, step=0.05)
iou_threshold = st.sidebar.slider("IoU Threshold", min_value=0.1, max_value=1.0, value=0.60, step=0.05)

# Settings for BLIP
st.sidebar.subheader("📝 Captioning Settings")
enable_captioning = st.sidebar.checkbox("Enable Image Captioning", value=True)

# Main Application Logic
if uploaded_file is not None:
    # Read the image
    image = Image.open(uploaded_file).convert("RGB")
    img_array = np.array(image)
    
    # Create two primary columns for output
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Original Image")
        st.image(image, use_container_width=True)
        
    # --- TASK 1: OBJECT DETECTION ---
    with col2:
        st.subheader("🔍 Object Detection Results")
        with st.spinner("Running YOLOv8..."):
            yolo_model = load_yolo_model()
            
            # Predict
            # Convert RGB to BGR for OpenCV / YOLO standards
            cv_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            results = yolo_model.predict(source=cv_img, conf=conf_threshold, iou=iou_threshold)
            
            # Plot results onto the image
            for r in results:
                annotated_img_bgr = r.plot()
                # Convert back to RGB for streamlit rendering
                annotated_img_rgb = cv2.cvtColor(annotated_img_bgr, cv2.COLOR_BGR2RGB)
                
            st.image(annotated_img_rgb, caption="Processed Image", use_container_width=True)
            
            # Print tabular bounding box details
            st.write("**Detected Objects:**")
            detected_any = False
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    detected_any = True
                    coords = [round(x, 2) for x in box.xyxy[0].tolist()]
                    conf = float(box.conf[0])
                    cls_id = int(box.cls[0])
                    cls_name = yolo_model.names[cls_id]
                    st.markdown(f"- **{cls_name.title()}**: {conf*100:.1f}% confidence | Bounding Box: `{coords}`")
            
            if not detected_any:
                st.info("No objects detected with the current confidence threshold.")

    # --- TASK 2: IMAGE CAPTIONING ---
    if enable_captioning:
        st.write("---")
        st.subheader("📝 Generated AI Caption")
        with st.spinner("Generating caption with BLIP..."):
            processor, blip_model, device = load_blip_model()
            
            # Preprocess and generate
            inputs = processor(images=image, return_tensors="pt").to(device)
            output = blip_model.generate(
                **inputs,
                max_new_tokens=20,
                num_beams=3,
                do_sample=False,
                repetition_penalty=1.4,
                length_penalty=1.2,
                early_stopping=True
            )
            caption = processor.decode(output[0], skip_special_tokens=True)
            
            # Display results beautifully
            st.success(f"**Caption:** \"{caption.capitalize()}\"")

else:
    # Welcome / Instruction placeholder state
    st.info("Please upload an image from the sidebar to begin.")
