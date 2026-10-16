import numpy as np
from skimage import io, color
def load_image(image_path):
"""
Load an image and convert to grayscale

"""

    #opening image file
    image = io.imread(image_path)


    #converting colored images to Grayscale or RGB
    if image.ndim   ==  3: #ndim tells how many dimensions an array has
       if image.shape[2] == 4:
            image = color.rgba2rgb(image)
       else:
            image = color.rgb2gray(image)

    #convert integers to float
    image = image.astype(float)

    if image.max() > 1.0:
        image /= 255.0

    return image



