import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from models import build_model

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

IMG_SIZE = 224
BATCH_SIZE = 16

def load_dataframe(csv_path, image_dir):
    df = pd.read_csv(csv_path)
    required = {"id", "diagnosis"}
    if not required.issubset(df.columns):
        raise ValueError("train.csv must contain id and diagnosis columns")

    def locate(row):
        stem = str(row["id"])
        for ext in [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"]:
            p = Path(image_dir) / f"{stem}{ext}"
            if p.exists():
                return str(p)
        return None

    df["path"] = df.apply(locate, axis=1)
    df = df.dropna(subset=["path"]).copy()
    df["diagnosis"] = df["diagnosis"].astype(int)
    return df

def decode(path, label):
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32) / 255.0
    return image, tf.one_hot(label, depth=5)

def make_dataset(df, training=False):
    ds = tf.data.Dataset.from_tensor_slices(
        (df["path"].values, df["diagnosis"].values)
    )
    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(len(df))
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="efficientnetb0",
                        choices=["resnet50", "densenet121", "efficientnetb0", "mobilenetv3"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--csv", default="data/train/train.csv")
    parser.add_argument("--images", default="data/train/images")
    args = parser.parse_args()

    df = load_dataframe(args.csv, args.images)

    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["diagnosis"]
    )

    train_ds = make_dataset(train_df, training=True)
    val_ds = make_dataset(val_df)

    classes = np.sort(train_df["diagnosis"].unique())
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=train_df["diagnosis"]
    )
    class_weights = {int(c): float(w) for c, w in zip(classes, weights)}

    model = build_model(args.model)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    Path("models").mkdir(exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            f"models/ruraldr_{args.model}.keras",
            monitor="val_accuracy",
            save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks
    )

    print("Training complete.")
    print("Best model:", f"models/ruraldr_{args.model}.keras")
    print("Classes:", CLASS_NAMES)

if __name__ == "__main__":
    main()
