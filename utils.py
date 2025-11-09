import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

class_labels = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

def predict_tumor(model_path, img_path):
    model = load_model(model_path)
    img = image.load_img(img_path, target_size=(224,224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    prediction = model.predict(img_array)
    result = class_labels[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    return result, confidence
