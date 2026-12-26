
import os
import sys
from pathlib import Path
import streamlit as st
import torch
from PIL import Image
from torchvision import models
from transformers import T5Tokenizer

ROOT = str(Path(__file__).resolve().parents[1])
BACKUP_MODELS = os.path.join(ROOT, "src/models")
CHECKPOINT = os.path.join(ROOT, "checkpoints/t5_multimodal_best.pth")
TOKENIZER_PATH = os.path.join(ROOT, "recovery_backup/t5_tokenizer")

sys.path.insert(0, BACKUP_MODELS)

from t5_multimodal_model import (
    ResNet50SpatialEncoder,
    PaperLensT5Multimodal
)

st.set_page_config(
    page_title="PaperLens | Scientific Figure QA",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 PaperLens")
st.caption("AI That Understands Scientific Figures")
st.divider()

@st.cache_resource
def load_paperlens():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    spatial_encoder = ResNet50SpatialEncoder(pretrained=True)

    model = PaperLensT5Multimodal(
        spatial_encoder=spatial_encoder,
        model_name="t5-small"
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)
    model.eval()

    tokenizer = T5Tokenizer.from_pretrained(TOKENIZER_PATH)

    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return model, tokenizer, transform, device


def generate_answer(model, tokenizer, transform, device,
                    image, question, caption=""):

    image = image.convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    text = (
        "question: " + question.strip()
        + " context: " + caption.strip()
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256
    ).to(device)

    with torch.no_grad():
        visual_features = model.spatial_encoder(image_tensor)
        visual_tokens = model.visual_projection(visual_features)

        text_embeddings = model.t5.shared(inputs["input_ids"])

        combined_embeddings = torch.cat(
            [visual_tokens, text_embeddings],
            dim=1
        )

        visual_mask = torch.ones(
            1,
            visual_tokens.size(1),
            dtype=inputs["attention_mask"].dtype,
            device=device
        )

        attention_mask = torch.cat(
            [visual_mask, inputs["attention_mask"]],
            dim=1
        )

        generated = model.t5.generate(
            inputs_embeds=combined_embeddings,
            attention_mask=attention_mask,
            max_new_tokens=64
        )

    return tokenizer.decode(
        generated[0],
        skip_special_tokens=True
    ).strip()


left, right = st.columns(2, gap="large")

with left:
    st.subheader("1. Upload Scientific Figure")

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, use_container_width=True)

with right:
    st.subheader("2. Ask a Question")

    question = st.text_area(
        "Your question",
        placeholder="Example: Which method achieved the highest accuracy?"
    )

    caption = st.text_area(
        "Figure caption (optional)",
        placeholder="Enter the figure caption..."
    )

    generate = st.button(
        "Generate Answer",
        type="primary",
        use_container_width=True
    )

st.divider()
st.subheader("3. PaperLens Answer")

if generate:
    if uploaded_file is None:
        st.warning("Please upload a figure.")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner("Loading model and generating answer..."):
                model, tokenizer, transform, device = load_paperlens()

                answer = generate_answer(
                    model,
                    tokenizer,
                    transform,
                    device,
                    image,
                    question,
                    caption
                )

            st.success("Answer generated")
            st.write(answer)

            st.caption(
                "Research prototype: generated answers may be incomplete "
                "or incorrect. Image preprocessing uses standard ImageNet "
                "transforms; the original training transform is not verified."
            )

        except Exception as e:
            st.error(f"Prediction failed: {str(e)}")

else:
    st.info("Upload a figure and enter a question to generate an answer.")

st.divider()
st.caption("PaperLens | Scientific Figure Question Answering")
