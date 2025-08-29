


import os
from PIL import Image





input_folder = "/home/vemund/Dokumenter/sd_wbui/stable-diffusion-webui/outputs/txt2img-images/2024-11-24/"
output_folder = "/home/vemund/Dokumenter/koding/DL_2/ArtificialImageGeneration/stable_images/"
images = []

for i in range(10):
    if not os.path.exists(output_folder + str(i)):
        os.makedirs(output_folder + str(i))
    for filename in os.listdir(input_folder + str(i)):
        full_path = os.path.join(input_folder + str(i), filename)
        with Image.open(full_path) as img:
            resized_img = img.resize((32, 32), Image.Resampling.LANCZOS)
            destination_path = os.path.join(output_folder + str(i), filename)
            resized_img.save(destination_path)






