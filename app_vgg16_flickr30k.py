
import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps
from torchvision import transforms

from models.vgg16_lstm_model import VGG16LSTMModel



PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "flickr30k"

VOCAB_PATH = DATA_DIR / "vocabulary.json"

CHECKPOINT_PATH = (
    PROJECT_ROOT / "checkpoints" /
    "best_vgg16_lstm_flickr30k.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_LENGTH = 30


st.set_page_config(
    page_title="VisionCaption AI",
    page_icon="V",
    layout="wide",
    initial_sidebar_state="expanded"
)



st.markdown("""
<style>

.stApp {
    background-color: #f5f7fb;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #172554;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748b;
    text-align: center;
    font-size: 17px;
    margin-bottom: 25px;
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    color: #1e293b;
}

.caption-card {
    background: #eaf1ff;
    border-left: 5px solid #2563eb;
    padding: 24px;
    border-radius: 12px;
    color: #172554;
    font-size: 21px;
    font-weight: 600;
    line-height: 1.6;
}

.info-card {
    background: white;
    border: 1px solid #e2e8f0;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 14px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)



image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


@st.cache_data
def load_vocabulary():

    with open(VOCAB_PATH, "r", encoding="utf-8") as file:
        vocab_data = json.load(file)

    word_to_id = {
        word: int(index)
        for word, index in vocab_data["word_to_index"].items()
    }

    id_to_word = {
        index: word
        for word, index in word_to_id.items()
    }

    return word_to_id, id_to_word



@st.cache_resource
def load_model(vocab_size):

    model = VGG16LSTMModel(
        vocab_size=vocab_size
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model



def generate_caption(model, image, word_to_id, id_to_word):

    image_tensor = image_transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    generated_words = []

    with torch.inference_mode():

        features = model.encoder(image_tensor)

        hidden = torch.tanh(
            model.decoder.feature_to_hidden(features)
        ).unsqueeze(0)

        cell = torch.tanh(
            model.decoder.feature_to_cell(features)
        ).unsqueeze(0)

        current_word = word_to_id["startseq"]

        for _ in range(MAX_LENGTH):

            token = torch.tensor(
                [[current_word]],
                dtype=torch.long,
                device=DEVICE
            )

            embedding = model.decoder.embedding(token)

            output, (hidden, cell) = model.decoder.lstm(
                embedding,
                (hidden, cell)
            )

            scores = model.decoder.fc(output[:, -1, :])

            predicted_id = scores.argmax(dim=1).item()

            predicted_word = id_to_word.get(
                predicted_id, "<unk>"
            )

            if predicted_word == "endseq":
                break

            if predicted_word not in [
                "<pad>", "startseq", "<unk>"
            ]:
                generated_words.append(predicted_word)

            current_word = predicted_id

    return " ".join(generated_words)



if not VOCAB_PATH.exists():
    st.error(f"Vocabulary file not found: {VOCAB_PATH}")
    st.stop()

if not CHECKPOINT_PATH.exists():
    st.error(f"Model checkpoint not found: {CHECKPOINT_PATH}")
    st.stop()



word_to_id, id_to_word = load_vocabulary()



st.markdown(
    '<div class="main-title">VisionCaption AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Transform your images into meaningful descriptions using Deep Learning'
    '</div>',
    unsafe_allow_html=True
)

st.divider()



with st.sidebar:

    st.title("Model Information")

    st.success("VGG16 + LSTM")

    st.markdown("**CNN Encoder**")
    st.write("VGG16")

    st.markdown("**Caption Decoder**")
    st.write("LSTM")

    st.markdown("**Training Dataset**")
    st.write("Flickr30k")

    st.markdown("**Vocabulary Size**")
    st.write(f"{len(word_to_id):,}")

    st.markdown("**Best Epoch**")
    st.write("6")

    st.markdown("**Best Validation Loss**")
    st.write("3.0295")

    st.divider()

    st.markdown("**Evaluation Results**")
    st.write("BLEU-1: 0.6300")
    st.write("BLEU-4: 0.1955")
    st.write("METEOR: 0.3976")
    st.write("CIDEr: 0.3653")

    st.divider()

    st.caption(f"Running on: {DEVICE}")



left_column, right_column = st.columns(
    [1, 1],
    gap="large"
)


with left_column:

    st.markdown(
        '<div class="section-title">Upload Your Image</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose an image from your device",
        type=["jpg", "jpeg", "png"],
        help="Upload a JPG, JPEG or PNG image."
    )

    generate_button = st.button(
        "Generate Caption",
        type="primary",
        use_container_width=True
    )


with right_column:

    st.markdown(
        '<div class="section-title">Image Preview</div>',
        unsafe_allow_html=True
    )

    if uploaded_file is not None:

        image = ImageOps.exif_transpose(
            Image.open(uploaded_file)
        ).convert("RGB")

        st.image(
            image,
            caption="Your uploaded image",
            use_container_width=True
        )

    else:

        st.info(
            "Your uploaded image will appear here."
        )



if generate_button:

    if uploaded_file is None:

        st.warning("Please upload an image first.")

    else:

        try:

            with st.spinner(
                "Analyzing your image with VGG16 + LSTM..."
            ):

                model = load_model(len(word_to_id))

                caption = generate_caption(
                    model,
                    image,
                    word_to_id,
                    id_to_word
                )

            st.divider()

            st.markdown(
                '<div class="section-title">Generated Caption</div>',
                unsafe_allow_html=True
            )

            if caption:

                st.markdown(
                    f'<div class="caption-card">{caption}</div>',
                    unsafe_allow_html=True
                )

                st.success("Caption generated successfully!")

            else:

                st.warning(
                    "The model could not generate a caption for this image."
                )

            st.caption(
                "Generated using VGG16 CNN Encoder + LSTM Decoder"
            )

        except Exception as error:

            st.error(f"Caption generation failed: {error}")


st.divider()


