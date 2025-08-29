import torch
from torchvision.utils import save_image

# Parameters
latent_dim = 100  # The dimensionality of the latent vector (noise)
num_classes = 10  # For example, 10 classes in dataset (e.g., CIFAR-10)

# Generator model definition
class Generator(torch.nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.label_embedding = torch.nn.Embedding(num_classes, num_classes)  # Embed labels to be used with z
        self.model = torch.nn.Sequential(
            torch.nn.ConvTranspose2d(latent_dim + num_classes, 256, 4, 1, 0, bias=False),
            torch.nn.BatchNorm2d(256),
            torch.nn.ReLU(True),
            torch.nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            torch.nn.BatchNorm2d(128),
            torch.nn.ReLU(True),
            torch.nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(True),
            torch.nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),
            torch.nn.Tanh()  # Output image range [-1, 1]
        )

    def forward(self, z, labels):
        label_embeddings = self.label_embedding(labels)
        label_embeddings = label_embeddings.view(label_embeddings.size(0), num_classes, 1, 1)  # Reshape to match z
        z = z.view(z.size(0), latent_dim, 1, 1)  # Reshape z to match the expected input
        z = torch.cat([z, label_embeddings], 1)  # Concatenate label embeddings with latent vector z
        return self.model(z)


# Load the trained generator model
generator = Generator().cuda()
generator.load_state_dict(torch.load("generator.pth"))
generator.eval()

# Generate an image conditioned on a specific label (e.g., label = 1)
label = torch.tensor([1]).cuda()  # Example: label = 1 (you can change it to generate other classes)
