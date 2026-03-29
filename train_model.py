import numpy as np
import os
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D,MaxPooling2D,Flatten,Dense,Dropout
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers,models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

img_size=128
batch_size=32

train_datagen=ImageDataGenerator(rescale=1./255,validation_split=0.2,rotation_range=20,zoom_range=0.2,horizontal_flip=True)

train_data=train_datagen.flow_from_directory(r'C:\Users\artis\Downloads\Dataset\Train',target_size=(img_size,img_size),batch_size=batch_size,class_mode='binary',subset='training')

val_data=train_datagen.flow_from_directory(r'C:\Users\artis\Downloads\Dataset\Train',target_size=(img_size,img_size),batch_size=batch_size,class_mode='binary',subset='validation')

model=models.Sequential([
    layers.Conv2D(32,(3,3),activation='relu',input_shape=(img_size,img_size,3)),
    layers.MaxPooling2D(),
    layers.Conv2D(64,(3,3),activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(128,(3,3),activation='relu'),
    layers.Flatten(),
    layers.Dense(128,activation='relu'),
    layers.Dense(1,activation='sigmoid')
])

model.compile(optimizer='adam',loss='binary_crossentropy',metrics=['accuracy'])

history=model.fit(train_data,validation_data=val_data,epochs=5)

import matplotlib.pyplot as plt
plt.plot(history.history['accuracy'],label="Training accuracy")
plt.plot(history.history['val_accuracy'],label='Validation Accuracy')

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Model Accuracy")
plt.legend()
plt.show()

model.save("model.h5")

print(os.path.exists(r'C:\Users\artis\Downloads\Dataset\Train'))