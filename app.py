import streamlit as st
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from utils import preprocess_image

model=tf.keras.models.load_model("model.h5")

st.set_page_config(page_title="Deepfake Detector",layout="centered")

st.title("Deepfake Detection App")
st.markdown("Upload an image to check whether it is Real or Fake")

uploaded_file=st.file_uploader("Upload an Image",type=["jpg","png","jpeg"])

if uploaded_file is not None:
    image=Image.open(uploaded_file)
    st.image(image,caption="Uploaded Image",use_column_width=True)

    img_array=np.array(image)
    processed=preprocess_image(img_array)

    prediction=model.predict(processed)[0][0]
    real_prob=1-prediction
    fake_prob=prediction
    st.subheader("Prediction Result")

    if prediction>0.6:
        st.error("Fake Image Detected")
    elif prediction<0.4:
        st.success("Real Image")
    else:
        st.warning("Not sure (low confidence)")

    st.subheader("Confidence Score")
    st.write(f"Real:{real_prob*100:.2f}%")
    st.write(f"Fake:{fake_prob*100:.2f}%")
    
    st.subheader("Probability Distribution")
    labels=['Real','Fake']
    values=[real_prob,fake_prob]

    fig,ax=plt.subplots()
    ax.bar(labels,values)
    ax.set_ylabel("Probability")
    ax.set_title("Prediction Confidence")

    st.pyplot(fig)