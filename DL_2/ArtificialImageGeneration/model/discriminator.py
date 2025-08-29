

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os



class Discriminator(nn.Module):
    def __init__(self, num_classes):
        super(Discriminator, self).__init__()

        self.label_emb = nn.Embedding(num_classes, num_classes)  # Embedding for labels
        self.model = nn.Sequential(
            nn.Conv2d(3 + num_classes, 64, 4, 2, 1, bias=False),  # Concatenating image and label
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()  # Output probability (real or fake)
        )

    def forward(self, img, labels):
        # Get the label embedding and concatenate with the image
        label_embedding = self.label_emb(labels)
        label_embedding = label_embedding.view(label_embedding.size(0), label_embedding.size(1), 1,
                                               1)  # Reshape label embedding
        label_embedding = label_embedding.expand_as(img)  # Expand label embedding to match image size
        combined_input = torch.cat([img, label_embedding], 1)  # Concatenate image with label embedding
        return self.model(combined_input)
