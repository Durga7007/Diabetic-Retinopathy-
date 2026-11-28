import numpy as np
import tensorflow as tf
import cv2

def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    # Backbones may be nested, so search recursively.
    for layer in reversed(model.layers):
        if hasattr(layer, "layers"):
            for sublayer in reversed(layer.layers):
                if isinstance(sublayer, tf.keras.layers.Conv2D):
                    return sublayer.name
    raise ValueError("No convolutional layer found.")

def make_gradcam(model, image_tensor, class_index=None, layer_name=None):
    if layer_name is None:
        layer_name = find_last_conv_layer(model)

    try:
        target_layer = model.get_layer(layer_name)
        grad_model = tf.keras.models.Model(
            [model.inputs],
            [target_layer.output, model.output]
        )
    except ValueError:
        # For nested application backbones, locate the layer by recursive name.
        target_layer = None
        for layer in model.layers:
            if hasattr(layer, "get_layer"):
                try:
                    target_layer = layer.get_layer(layer_name)
                    break
                except ValueError:
                    pass
        if target_layer is None:
            raise

        grad_model = tf.keras.models.Model(
            [model.inputs],
            [target_layer.output, model.output]
        )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_tensor)
        if class_index is None:
            class_index = tf.argmax(predictions[0])
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(1, 2))

    conv_outputs = conv_outputs[0]
    pooled_grads = pooled_grads[0]

    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_value = tf.reduce_max(heatmap)
    heatmap = heatmap / (max_value + tf.keras.backend.epsilon())

    return heatmap.numpy()

def overlay_heatmap(original_rgb, heatmap, alpha=0.4):
    h, w = original_rgb.shape[:2]
    heatmap = cv2.resize(heatmap, (w, h))
    heatmap_uint8 = np.uint8(255 * heatmap)

    color_map = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    color_map = cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(original_rgb, 1 - alpha, color_map, alpha, 0)
    return overlay
