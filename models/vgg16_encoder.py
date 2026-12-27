
import torch
import torch.nn as nn
from torchvision import models


class VGG16Encoder(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()

        weights = models.VGG16_Weights.DEFAULT if pretrained else None
        vgg16 = models.vgg16(weights=weights)

        self.features = vgg16.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        
        for parameter in self.features.parameters():
            parameter.requires_grad = False

       
        for layer in self.features[24:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True

        self.feature_dim = 512

    def forward(self, images):

        
        x = self.features(images)
        x = self.pool(x)
        x = torch.flatten(x, start_dim=1)

        return x
