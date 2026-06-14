import os
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

# Configuration
CSV_PATH = os.path.join("dataset", "HAM10000_metadata.csv")
IMG_DIR_1 = os.path.join("dataset", "HAM10000_images_part_1")
IMG_DIR_2 = os.path.join("dataset", "HAM10000_images_part_2")
MODEL_SAVE_PATH = os.path.join("models", "skin_cancer_model.keras")
ENCODER_SAVE_PATH = os.path.join("models", "class_names.pkl")

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5 # Reduced for debugging/running efficiency. Increase for production.

def get_image_path(image_id):
    """Check both dataset directories for the image file."""
    path1 = os.path.join(IMG_DIR_1, f"{image_id}.jpg")
    if os.path.exists(path1):
        return path1
    path2 = os.path.join(IMG_DIR_2, f"{image_id}.jpg")
    if os.path.exists(path2):
        return path2
    return None

def build_model(num_classes):
    """Build a MobileNetV2 transfer learning model."""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    # Freeze the base model for initial training
    base_model.trainable = False

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        # MobileNetV2 expects pixel values in [-1, 1], so we rescale from [0, 255]
        tf.keras.layers.Rescaling(1./127.5, offset=-1),
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def load_image_and_label(path, label):
    """tf.data map function for reading and decoding images."""
    img = tf.io.read_file(path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    return img, label

def create_dataset(paths, labels, is_training=False):
    """Create an optimized tf.data.Dataset."""
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if is_training:
        ds = ds.shuffle(buffer_size=1000)
    ds = ds.map(load_image_and_label, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds

def main():
    print("Loading metadata...")
    df = pd.read_csv(CSV_PATH)
    
    # Map image paths
    df["path"] = df["image_id"].apply(get_image_path)
    
    # Drop rows where images weren't found
    missing_imgs = df["path"].isnull().sum()
    if missing_imgs > 0:
        print(f"Warning: {missing_imgs} images not found.")
        df = df.dropna(subset=["path"])
        
    print(f"Total valid images: {len(df)}")
    
    # Encode labels
    encoder = LabelEncoder()
    df["label"] = encoder.fit_transform(df["dx"])
    num_classes = len(encoder.classes_)
    print(f"Classes: {encoder.classes_}")

    # Ensure models directory exists
    os.makedirs("models", exist_ok=True)
    
    # Save the encoder for the app
    joblib.dump(encoder.classes_, ENCODER_SAVE_PATH)
    print(f"Saved class names to {ENCODER_SAVE_PATH}")
    
    # Train/Val Split
    X_train, X_val, y_train, y_val = train_test_split(
        df["path"].to_numpy(), 
        df["label"].to_numpy(), 
        test_size=0.2, 
        random_state=42, 
        stratify=df["label"].to_numpy()
    )
    
    print(f"Training on {len(X_train)} samples, validating on {len(X_val)} samples.")
    
    # Create tf.data datasets
    train_ds = create_dataset(X_train, y_train, is_training=True)
    val_ds = create_dataset(X_val, y_val, is_training=False)
    
    # Build and train model
    print("Building MobileNetV2 model...")
    model = build_model(num_classes)
    model.summary()
    
    print("Starting training...")
    # Add early stopping to prevent over-training and speed up debugging
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", 
        patience=2, 
        restore_best_weights=True
    )
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[early_stop]
    )
    
    # Save model
    model.save(MODEL_SAVE_PATH)
    print(f"Model saved successfully to {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()
