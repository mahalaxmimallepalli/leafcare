# LeafCare: AI Plant Disease Detector
Upload a leaf photo to get the likely disease and a confidence score.

- Model: pretrained MobileNetV2 (ombhojane/healthyPlantsModel on Hugging Face), fine-tuned on the PlantVillage dataset by its author.
- App: built with Streamlit and Hugging Face Transformers.
- Low-confidence results ask the user to consult an expert.
- Limitation: trained on lab-style leaf images, so real-field photos may be less accurate.

Built by Mallepalli Mahalaxmi for Adaptics 2026.
