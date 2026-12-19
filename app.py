import streamlit as st
from PIL import Image
from transformers import pipeline

st.set_page_config(page_title="LeafCare", page_icon="🌿")
st.title("🌿 LeafCare: AI Plant Disease Detector")
st.write("Upload a leaf photo to get the likely disease and a confidence score. "
         "This supports, not replaces, expert advice.")

@st.cache_resource
def load_model():
    # Pretrained MobileNetV2 plant disease model (PlantVillage dataset)
    return pipeline("image-classification", model="ombhojane/healthyPlantsModel", image_processor="google/mobilenet_v2_1.0_224")

def clean(label):
    return label.replace("___", " - ").replace("_", " ")

file = st.file_uploader("Upload a leaf photo", type=["jpg", "jpeg", "png"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, caption="Your photo", use_container_width=True)
    with st.spinner("Analysing..."):
        top = load_model()(img, top_k=3)
    best = top[0]
    name, conf = clean(best["label"]), best["score"] * 100
    st.subheader(name)
    st.progress(min(int(conf), 100), text=f"Confidence: {conf:.1f}%")
    if conf < 70:
        st.warning("Not sure. Please ask an agriculture expert or try a clearer photo.")
    elif "healthy" in name.lower():
        st.success("The leaf looks healthy. Keep monitoring it.")
    else:
        st.error("Possible disease found. Confirm with a local expert before treating.")
    st.write("**Other possibilities:**")
    for t in top[1:]:
        st.write(f"- {clean(t['label'])} ({t['score']*100:.1f}%)")
