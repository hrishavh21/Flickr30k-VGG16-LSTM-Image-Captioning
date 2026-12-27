
import torch.nn as nn

from models.vgg16_encoder import VGG16Encoder
from training.lstm_decoder import LSTMDecoder


class VGG16LSTMModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_size=256,
        hidden_size=512
    ):
        super().__init__()

        self.encoder = VGG16Encoder(pretrained=True)

        self.decoder = LSTMDecoder(
            feature_size=512,
            embedding_size=embedding_size,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            num_layers=1,
            dropout=0.3
        )

    def forward(self, images, captions):

        features = self.encoder(images)

        outputs = self.decoder(
            features,
            captions
        )

        return outputs
