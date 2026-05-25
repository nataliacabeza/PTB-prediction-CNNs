# libraries

import tensorflow as tf
from tensorflow import keras
from keras import layers
from keras.applications import EfficientNetB4
from keras.layers import GlobalAveragePooling2D, Dropout, Dense, Input
from keras.models import Model


DataAug = keras.Sequential([
    layers.RandomRotation(factor=0.10, seed = 42),           # rotation +- 10 °
    layers.RandomTranslation(height_factor=0.05, width_factor=0.05, seed = 42),
    layers.RandomContrast(factor=0.20, seed = 42),
], name="data_augmentation")


### Function to build the model
IMG_WIDTH = 256
IMG_HEIGHT = 280

def build_model(img_w = IMG_WIDTH, img_h = IMG_HEIGHT, dropout_rate = 0.2):

    inp = Input(shape = (img_w, img_h , 3))
    x = DataAug(inp) # data augmentation only applied to train data
    base_model = EfficientNetB4(weights =  'imagenet', include_top = False, input_tensor = x)

    base_model.trainable = False # for only performing feature extraction

    y = GlobalAveragePooling2D()(base_model.output)
    y = Dropout(dropout_rate)(y)

    out = Dense(1, activation = "sigmoid")(y)

    model =  Model(inputs = inp, outputs = out)

    return model, base_model