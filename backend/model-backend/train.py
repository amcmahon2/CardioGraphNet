import tensorflow as tf
from tensorflow import keras
from keras._tf_keras.keras.preprocessing.image import ImageDataGenerator


def train_model():
    train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=30)#, ...)
    train_generator = train_datagen.flow_from_directory(
        'dataset/train', target_size=(224, 224), batch_size=32, class_mode='categorical'
    )
    
    model = create_model()  # Function to define the CNN architecture
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    model.fit(train_generator, epochs=10, steps_per_epoch=100)  # Adjust as necessary
    
    model.save('CardioGraphNet_model/saved_model/cardiographnet_model.h5')

def create_model():
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(4, activation='softmax')  # For 4 classes
    ])
    return model

if __name__ == "__main__":
    train_model()