import cv2
import numpy as np

img_size=128

def preprocess_image(image):
    img=cv2.resize(image,(img_size,img_size))

    img=img/255.0
    img=np.reshape(img,(1,img_size,img_size,3))
    return img