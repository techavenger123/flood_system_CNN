import rasterio, cv2
import numpy as np

def preprocess(url):
    with rasterio.open(url) as src:
        img = src.read(1)

    img = (img - img.min()) / (img.max() - img.min() + 1e-6)
    img = cv2.resize(img, (256,256))
    return img.reshape(1,1,256,256).astype("float32")
