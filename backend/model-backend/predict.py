import tensorflow as tf
from tensorflow import keras
from keras._tf_keras.keras.preprocessing.image import ImageDataGenerator
import numpy as np

def make_prediction(image_path):
    model = tf.keras.models.load_model('CardioGraphNet_model/saved_model/cardiographnet_model.h5')
    
    img = ImageDataGenerator.load_img(image_path, target_size=(224, 224))
    img_array = ImageDataGenerator.img_to_array(img) / 255.0  # Normalize image
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions, axis=1)
    
    #map predicted class index to class label
    class_labels = ['Myocardial Infarction', 'History of Myocardial Infarction', 'Arrhythmia', 'Normal']
    predicted_label = class_labels[predicted_class[0]]
    
    return predicted_label