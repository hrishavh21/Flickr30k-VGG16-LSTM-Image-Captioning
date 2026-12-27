# Flickr30k Image Captioning using VGG16 + LSTM

## Introduction

This project focuses on automatic image caption generation using deep learning. It combines **VGG16 (Convolutional Neural Network)** for extracting visual features from images and **LSTM (Long Short-Term Memory)** for generating natural-language descriptions.

The model takes an image as input, extracts its visual information using VGG16, and generates a descriptive caption word by word using the LSTM decoder.

The project uses the **Flickr30k dataset**, which contains images paired with multiple human-written captions.

## Key Features

- Image feature extraction using pretrained VGG16.
- Sequential caption generation using LSTM.
- Flickr30k dataset for training and evaluation.
- Image preprocessing and vocabulary generation.
- Model training and evaluation.
- Streamlit-based image captioning interface.

## Technologies Used

- Python
- PyTorch
- Torchvision
- VGG16
- LSTM
- NLTK
- Streamlit
- CUDA

## Project Structure

```text
Flickr30k_VGG16_Project/
│
├── checkpoints/
├── models/
├── training/
├── inference/
├── tests/
├── app_vgg16_flickr30k.py
├── requirements.txt
└── README.md
```

## Installation and Execution

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app_vgg16_flickr30k.py
```

Make sure the Flickr30k dataset is downloaded and configured at the expected location.

## Other Image Captioning Projects

This project is part of a series of three implementations exploring different approaches to image caption generation.

| Project | Dataset | CNN Encoder | Caption Decoder |
|---|---|---|---|
| Flickr8k Image Captioning | Flickr8k | ResNet50 | Project-specific decoder |
| Current Project | Flickr30k | VGG16 | LSTM |
| Transformer Image Captioning | Flickr30k | VGG16 | Transformer |

### 1. Flickr8k + ResNet50

**Repository:** [Flickr8k + ResNet50](https://github.com/hrishavh21/Flickr8k_ResNet50_Captioning)

### 2. Flickr30k + VGG16 + Transformer

An advanced implementation using the same Flickr30k dataset and VGG16 encoder, but replacing the LSTM decoder with a Transformer decoder using multi-head attention.

**Repository:** [Flickr30k VGG16 Transformer](https://github.com/hrishavh21/Flickr30k-VGG16-Transformer-Image-Captioning)

---

**Project Goal:** To explore deep learning techniques for understanding images and automatically generating meaningful textual descriptions.