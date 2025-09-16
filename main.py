# Step 1: Install required libraries
!pip install transformers
!pip install torch torchvision
!pip install pillow

# Step 2: Import libraries
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import io

# Step 3: Upload image manually
from google.colab import files
uploaded = files.upload()

# Step 4: Load the image
image_path = list(uploaded.keys())[0]  # First uploaded image
raw_image = Image.open(image_path).convert('RGB')

# Step 5: Load BLIP model
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

# Step 6: Generate caption
inputs = processor(images=raw_image, return_tensors="pt")
out = model.generate(**inputs)
caption = processor.decode(out[0], skip_special_tokens=True)

# Step 7: Show image and caption
plt.imshow(raw_image)
plt.title(caption)
plt.axis('off')
plt.show()

# Step 8: Print caption separately
print("🖼️ Generated Caption:", caption)
