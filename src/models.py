import tensorflow as tf

NUM_CLASSES = 5

def build_model(name="efficientnetb0", input_shape=(224, 224, 3), trainable_backbone=False):
    name = name.lower()

    constructors = {
        "resnet50": tf.keras.applications.ResNet50,
        "densenet121": tf.keras.applications.DenseNet121,
        "efficientnetb0": tf.keras.applications.EfficientNetB0,
        "mobilenetv3": tf.keras.applications.MobileNetV3Small,
    }

    if name not in constructors:
        raise ValueError(f"Unsupported model: {name}")

    Backbone = constructors[name]

    backbone = Backbone(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape
    )
    backbone.trainable = trainable_backbone

    inputs = tf.keras.Input(shape=input_shape)
    x = backbone(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

    return tf.keras.Model(inputs, outputs, name=f"ruraldr_{name}")
