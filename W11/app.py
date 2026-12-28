import os
import torch
import numpy as np
import streamlit as st
from PIL import Image
from datasets import load_dataset
from transformers import CLIPProcessor, CLIPModel
from sklearn.metrics.pairwise import cosine_similarity

# Display top 5 recommendation
top_k = 5

# Set up the web page
st.set_page_config(page_title="Fashion Recommendation System", layout="wide")

# Save model and data in memory so they load only once
@st.cache_resource
def load_artifacts():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir = "./fashion_clip_model"

    # Load the trained CLIP model
    model = CLIPModel.from_pretrained(save_dir).to(device)

    # Load the processor used for images and text
    processor = CLIPProcessor.from_pretrained(save_dir)

    # Load saved embeddings
    embeddings = np.load(os.path.join(save_dir, "embeddings.npy"))

    # Load fashion dataset
    dataset = load_dataset("PestoRosso/lamoda-fashion-product-images")
    if "train" in dataset:
        dataset = dataset["train"]

    # Use train split if available
    dataset_subset = dataset.select(range(min(1000, len(dataset))))

    return device, model, processor, embeddings, dataset_subset

# Show loading message while data is loading
with st.spinner("Loading fine-tuned model and fashion catalog..."):
    device, model, processor, embeddings, dataset_subset = load_artifacts()

# Show recommended items on the page
def display_recommendations(top_indices, similarities):
    cols = st.columns(len(top_indices))
    for col, idx in zip(cols, top_indices):
        idx = int(idx)
        item = dataset_subset[idx]
        with col:
            st.image(item["image"], use_container_width=True)
            title = item.get("product_display_name", f"Item {idx}")
            category = item.get("sub_category", "Unknown")
            st.caption(f"**{title}**")

st.title("Fashion Recommendation System")

# Text input from user
text_query = st.text_input("Describe the fashion item", placeholder="e.g., red casual shirt")

# Image upload from user
uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

# Show uploaded image
if uploaded_file:
    query_img = Image.open(uploaded_file).convert("RGB")
    st.image(query_img, caption="Uploaded Image", width=200)

# Search button
if st.button("Get Recommendations", type="primary"):

    similarities = None

    # Search using text
    if text_query:
        inputs = processor(text=[text_query], return_tensors="pt", padding=True).to(device)

        # Get text features from the model
        with torch.no_grad():
            text_features = model.get_text_features(**inputs)

        if not isinstance(text_features, torch.Tensor):
            text_features = text_features.pooler_output

        # Convert features to embeddings
        text_emb = text_features.detach().cpu().numpy()

        # Normalize embeddings
        text_emb = text_emb / np.linalg.norm(text_emb, axis=1, keepdims=True)

        # Compare text embedding with dataset embeddings
        text_sim = cosine_similarity(text_emb, embeddings)[0]

        similarities = text_sim

    # Search using image
    if uploaded_file:
        inputs = processor(
            images=query_img,
            return_tensors="pt"
        ).to(device)

        # Get image features from the model
        with torch.no_grad():
            img_features = model.get_image_features(**inputs)

        if not isinstance(img_features, torch.Tensor):
            img_features = img_features.pooler_output

        # Convert features to embeddings
        img_emb = img_features.detach().cpu().numpy()

        # Normalize embeddings
        img_emb = img_emb / np.linalg.norm(img_emb, axis=1, keepdims=True)

        # Compare image embedding with dataset embeddings
        img_sim = cosine_similarity(img_emb, embeddings)[0]

        # If only image is used
        if similarities is None:
            similarities = img_sim
        else:
            # Combine text + image scores
            similarities = (text_sim + img_sim) / 2

    # Show top matching products
    if similarities is not None:
        top_indices = np.argsort(similarities)[::-1][:top_k]

        st.subheader(f"Top {top_k} Recommendations")
        display_recommendations(top_indices, similarities)
    else:
        st.warning("Please enter text, upload an image, or both.")
