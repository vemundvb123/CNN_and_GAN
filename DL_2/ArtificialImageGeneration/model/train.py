import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os

# Parameters
batch_size = 64
image_size = 32  # We are working with 32x32 images
latent_dim = 100  # The dimensionality of the latent vector (noise)
epochs = 10  # Set the number of training epochs
learning_rate = 0.0002
num_classes = 10  # For example, 10 classes in dataset (e.g., CIFAR-10)

# Data loader for 32x32 images (assuming your images are in "images/")
transform = transforms.Compose([
    transforms.Resize(image_size),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # Normalize to [-1, 1] range for GANs (for RGB images)
])

path_images = "/home/vemund/Dokumenter/koding/DL_2/ArtificialImageGeneration/images"
dataset = datasets.ImageFolder(path_images, transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Create output folder if it doesn't exist
if not os.path.exists("generated_images"):
    os.makedirs("generated_images")


# Generator model
class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.label_embedding = nn.Embedding(num_classes, num_classes)  # Embed labels to be used with z
        self.model = nn.Sequential(
            nn.ConvTranspose2d(latent_dim + num_classes, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),
            nn.Tanh()  # Output image range [-1, 1]
        )

    def forward(self, z, labels):
        label_embeddings = self.label_embedding(labels)
        label_embeddings = label_embeddings.view(label_embeddings.size(0), num_classes, 1, 1)  # Reshape to match z
        z = z.view(z.size(0), latent_dim, 1, 1)  # Reshape z to match the expected input
        z = torch.cat([z, label_embeddings], 1)  # Concatenate label embeddings with latent vector z
        return self.model(z)


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.label_embedding = nn.Embedding(num_classes, num_classes)  # Embed labels for discriminator
        self.model = nn.Sequential(
            nn.Conv2d(3 + num_classes, 64, 4, 2, 1, bias=False),  # Image + label concatenation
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
        # Embed the labels
        label_embeddings = self.label_embedding(labels)  # Shape: [batch_size, num_classes]

        # Reshape label embeddings to match image size
        label_embeddings = label_embeddings.view(label_embeddings.size(0), num_classes, 1, 1)  # Shape: [batch_size, num_classes, 1, 1]

        # Expand label embeddings to the image size (matching width and height)
        label_embeddings = label_embeddings.expand(-1, -1, img.size(2), img.size(3))  # Shape: [batch_size, num_classes, H, W]

        # Concatenate image and label embeddings along the channel axis
        img = torch.cat([img, label_embeddings], 1)  # Concatenate along the channel dimension

        # Pass through the model
        output = self.model(img)

        # Squeeze the output to match the expected shape [batch_size, 1] for BCELoss
        return output.view(output.size(0), -1)  # Flatten the output to [batch_size, 1]


# Initialize models
generator = Generator().cuda()
discriminator = Discriminator().cuda()

# Loss and optimizers
criterion = nn.BCELoss()
optimizer_g = optim.Adam(generator.parameters(), lr=learning_rate, betas=(0.5, 0.999))
optimizer_d = optim.Adam(discriminator.parameters(), lr=learning_rate, betas=(0.5, 0.999))

# Training loop
for epoch in range(epochs):
    for i, (imgs, labels) in enumerate(dataloader):
        # Move data to GPU
        real_imgs = imgs.cuda()
        labels = labels.cuda()

        # Create labels for real and fake images
        valid = torch.ones(imgs.size(0), 1).cuda()  # Real labels (ones)
        fake = torch.zeros(imgs.size(0), 1).cuda()  # Fake labels (zeros)

        # Train the Discriminator
        optimizer_d.zero_grad()

        # Generate a batch of fake images
        z = torch.randn(imgs.size(0), latent_dim).cuda()  # Latent vector
        gen_imgs = generator(z, labels)  # Generate images conditioned on labels

        # Calculate the discriminator loss on real and fake images
        real_loss = criterion(discriminator(real_imgs, labels), valid)
        fake_loss = criterion(discriminator(gen_imgs.detach(), labels), fake)  # Detach to avoid training generator
        d_loss = (real_loss + fake_loss) / 2  # Average the losses

        # Backpropagate and update discriminator
        d_loss.backward()
        optimizer_d.step()

        # Train the Generator
        optimizer_g.zero_grad()

        # Calculate the generator loss (we want the discriminator to classify generated images as real)
        g_loss = criterion(discriminator(gen_imgs, labels), valid)

        # Backpropagate and update generator
        g_loss.backward()
        optimizer_g.step()

        # Print the losses for every 100th batch
        if i % 100 == 0:
            print(
                f"Epoch {epoch}/{epochs} | Batch {i}/{len(dataloader)} | D Loss: {d_loss.item()} | G Loss: {g_loss.item()}")

        # Save images every 500th batch
        if i % 500 == 0:
            save_image(gen_imgs.data[:25], f"generated_images/{epoch}_{i}.png", nrow=5, normalize=True)




# Saving final models
torch.save(generator.state_dict(), "generator.pth")
torch.save(discriminator.state_dict(), "discriminator.pth")

