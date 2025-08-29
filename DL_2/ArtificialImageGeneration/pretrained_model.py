




from PIL import Image
import os

# Path to your folder containing images
image_folder = "images"
images = []

# Load all images from the folder
for filename in os.listdir(image_folder):
    if filename.endswith(".jpg") or filename.endswith(".png"):
        img_path = os.path.join(image_folder, filename)
        img = Image.open(img_path)
        images.append(img)




from diffusers import StableDiffusionPipeline
import torch

# Load pre-trained model (Stable Diffusion v1.4 in this case)
# Load the Stable Diffusion model
model_id = "runwayml/stable-diffusion-v1-5"  # Stable Diffusion v1.5 model
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
pipe.to("cuda")  # Use GPU if available

# Set the resolution to 32x32 (this is the key part)
height = 128
width = 128

# Create a prompt for generating plane images
prompt = "airplane"

# Generate an image at 32x32 resolution
generated_image = pipe(prompt, height=height, width=width).images[0]

# Show the generated image
generated_image.show()

# Optionally save the generated image
folder = "art_images/"
generated_image.save(folder + "generated_plane_32x32.png")


