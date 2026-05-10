"""
LeafSense Pro — AI Model Training Script
Train MobileNetV2 on the PlantVillage dataset.

Usage:
    python train_model.py --data dataset/ --epochs 15 --batch 32

Requirements:
    pip install tensorflow keras pillow numpy scikit-learn matplotlib
"""
import os, json, argparse
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Windows CPU builds can crash with oneDNN/MKL memory-object errors on some machines.
# Disable oneDNN optimizations by default for stability (can be overridden by env var).
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

try:
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        GlobalAveragePooling2D,
        Dense,
        Dropout,
        BatchNormalization,
        RandomFlip,
        RandomRotation,
        RandomZoom,
        RandomTranslation,
        RandomContrast,
        Rescaling,
    )
    from tensorflow.keras.callbacks import (ModelCheckpoint, EarlyStopping,
                                            ReduceLROnPlateau, TensorBoard)
    from tensorflow.keras.optimizers import Adam
    print(f"✓ TensorFlow {tf.__version__} ready")
except ImportError:
    print("✗ TensorFlow not installed. Run: pip install tensorflow")
    exit(1)

# sklearn is optional (nice reports). Training works without it.
try:
    from sklearn.metrics import classification_report
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False

# ── Config ─────────────────────────────────────────────────────────
IMG_SIZE    = 224
BATCH_SIZE  = 32
EPOCHS      = 15
FINETUNE    = True
FINETUNE_AT = 100          # Unfreeze from this layer index onward
MODEL_DIR   = "models"
MODEL_PATH  = os.path.join(MODEL_DIR, "plant_model.h5")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")
LOG_DIR     = "logs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

def _save_class_names(class_names):
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(list(class_names), f, indent=2, ensure_ascii=False)
    print(f"✓ Saved class names → {CLASS_NAMES_PATH} ({len(class_names)} classes)")


def _load_from_split_folders(data_dir, batch_size):
    """
    Load dataset when you already have:
      data_dir/train/<ClassName>/*.jpg
      data_dir/val/<ClassName>/*.jpg
      data_dir/test/<ClassName>/*.jpg
    """
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=True,
        seed=1337,
    )
    class_names = train_ds.class_names
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="int",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_ds, val_ds, test_ds, class_names


def _split_dataset_by_batches(ds, first_frac):
    """Split a dataset into (first_part, second_part) by batches."""
    n_batches = tf.data.experimental.cardinality(ds).numpy()
    if n_batches < 0:
        n_batches = sum(1 for _ in ds)
    first_batches = max(1, int(n_batches * first_frac))
    return ds.take(first_batches), ds.skip(first_batches)


def _load_train_val_only(data_dir, batch_size, test_from_val_frac=0.5):
    """
    Load dataset when you have:
      data_dir/train/<ClassName>/*.jpg
      data_dir/val/<ClassName>/*.jpg
    and automatically split val into validation + test.
    """
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=True,
        seed=1337,
    )
    class_names = train_ds.class_names

    full_val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        labels="inferred",
        label_mode="int",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=True,
        seed=1337,
    )

    val_ds, test_ds = _split_dataset_by_batches(full_val_ds, 1.0 - test_from_val_frac)
    return train_ds, val_ds, test_ds, class_names


def _load_and_auto_split(data_dir, batch_size, val_frac=0.1, test_frac=0.1):
    """
    Load dataset from the common PlantVillage structure:
      data_dir/<ClassName>/*.jpg
    and automatically split into train/val/test.
    """
    full_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="int",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=batch_size,
        shuffle=True,
        seed=1337,
    )
    class_names = full_ds.class_names

    n_batches = tf.data.experimental.cardinality(full_ds).numpy()
    if n_batches < 0:
        # Fallback (rare): materialize count once
        n_batches = sum(1 for _ in full_ds)
    val_batches = max(1, int(n_batches * val_frac))
    test_batches = max(1, int(n_batches * test_frac))

    val_ds = full_ds.take(val_batches)
    test_ds = full_ds.skip(val_batches).take(test_batches)
    train_ds = full_ds.skip(val_batches + test_batches)

    return train_ds, val_ds, test_ds, class_names


def build_datasets(data_dir, batch_size=BATCH_SIZE):
    """Build train / validation / test tf.data datasets."""
    print(f"\n📂 Loading data from: {data_dir}")

    has_train_val_test = all(
        os.path.isdir(os.path.join(data_dir, x)) for x in ("train", "val", "test")
    )
    has_train_val_only = all(
        os.path.isdir(os.path.join(data_dir, x)) for x in ("train", "val")
    ) and not os.path.isdir(os.path.join(data_dir, "test"))

    if has_train_val_test:
        print("✓ Detected split folders: train/ val/ test/")
        train_ds, val_ds, test_ds, class_names = _load_from_split_folders(
            data_dir, batch_size
        )
    elif has_train_val_only:
        print("✓ Detected split folders: train/ val/ (no test). Splitting val → val+test…")
        train_ds, val_ds, test_ds, class_names = _load_train_val_only(
            data_dir, batch_size
        )
    else:
        print("✓ Detected single-folder dataset. Auto-splitting into train/val/test…")
        train_ds, val_ds, test_ds, class_names = _load_and_auto_split(
            data_dir, batch_size
        )

    _save_class_names(class_names)
    print(f"✓ {len(class_names)} classes found: {class_names[:3]}…")

    # Performance
    autotune = tf.data.AUTOTUNE
    # IMPORTANT: do NOT cache in RAM by default — PlantVillage is large and can OOM.
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    test_ds = test_ds.prefetch(autotune)
    return train_ds, val_ds, test_ds, class_names


def maybe_cache(ds, cache):
    """
    cache:
      - None/False: no caching
      - True: in-memory caching (not recommended for large datasets)
      - str path: on-disk cache file
    """
    if not cache:
        return ds
    if cache is True:
        return ds.cache()
    return ds.cache(cache)


def build_model(num_classes):
    """Build MobileNetV2 transfer learning model."""
    augment = tf.keras.Sequential(
        [
            RandomFlip("horizontal"),
            RandomRotation(0.08),
            RandomZoom(0.15),
            RandomTranslation(0.08, 0.08),
            RandomContrast(0.15),
        ],
        name="augment",
    )

    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base.trainable = False  # Freeze base initially

    model = Sequential([
        Rescaling(1.0 / 255.0),
        augment,
        base,
        GlobalAveragePooling2D(),
        BatchNormalization(),
        Dense(256, activation="relu"),
        Dropout(0.45),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax"),
    ], name="LeafSense_MobileNetV2")

    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    return model, base


def get_callbacks(phase="transfer"):
    """Return training callbacks."""
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    return [
        ModelCheckpoint(
            MODEL_PATH, monitor="val_accuracy",
            save_best_only=True, verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss", patience=5,
            restore_best_weights=True, verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.3,
            patience=3, min_lr=1e-7, verbose=1,
        ),
        TensorBoard(
            log_dir=os.path.join(LOG_DIR, f"{phase}_{ts}"),
            histogram_freq=1,
        ),
    ]


def plot_history(history, title="Training History", save_path=None):
    """Plot and save training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(title, fontsize=14, fontweight="bold")

    epochs = range(1, len(history.history["accuracy"]) + 1)

    # Accuracy
    axes[0].plot(epochs, history.history["accuracy"],    "o-", label="Train", color="#4a8c62")
    axes[0].plot(epochs, history.history["val_accuracy"],"s--",label="Validation", color="#d4a843")
    axes[0].set_title("Model Accuracy"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(epochs, history.history["loss"],    "o-", label="Train", color="#4a8c62")
    axes[1].plot(epochs, history.history["val_loss"],"s--",label="Validation", color="#d4a843")
    axes[1].set_title("Model Loss"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = save_path or os.path.join(MODEL_DIR, "training_history.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"✓ Training curves saved → {path}")
    plt.show()


def evaluate_model(model, test_gen, class_names):
    """Evaluate model and print metrics."""
    print("\n📊 Evaluating on test set…")
    loss, acc = model.evaluate(test_gen, verbose=1)
    print(f"\n  Test Accuracy : {acc*100:.2f}%")
    print(f"  Test Loss     : {loss:.4f}")

    # Per-class report
    preds = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = np.concatenate([y.numpy() for _, y in test_gen], axis=0)
    if HAS_SKLEARN:
        print("\n📋 Classification Report:")
        print(classification_report(y_true, y_pred, target_names=class_names, digits=3))
    else:
        print("\n(i) Install scikit-learn for a detailed classification report.")

    return acc


def train(data_dir, epochs=EPOCHS, batch_size=BATCH_SIZE, finetune=FINETUNE, cache=False):
    print("\n" + "═"*60)
    print("   LeafSense Pro — Model Training")
    print("═"*60)

    train_gen, val_gen, test_gen, class_names = build_datasets(data_dir, batch_size)
    # Optional caching (prefer disk cache if enabled)
    train_gen = maybe_cache(train_gen, cache)
    val_gen = maybe_cache(val_gen, cache)
    test_gen = maybe_cache(test_gen, cache)
    num_classes = len(class_names)

    # Phase 1: Transfer Learning (frozen base)
    print("\n🔒 Phase 1 — Transfer Learning (frozen base)")
    model, base = build_model(num_classes)
    h1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=min(epochs, 10),
        callbacks=get_callbacks("transfer"),
        verbose=1,
    )

    # Phase 2: Fine-tuning (unfreeze top layers)
    if finetune:
        print(f"\n🔓 Phase 2 — Fine-tuning (unfreezing from layer {FINETUNE_AT})")
        base.trainable = True
        for layer in base.layers[:FINETUNE_AT]:
            layer.trainable = False

        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        h2 = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            initial_epoch=min(epochs, 10),
            callbacks=get_callbacks("finetune"),
            verbose=1,
        )
        # Merge histories for plotting
        for key in h1.history:
            h1.history[key] += h2.history.get(key, [])

    plot_history(h1, title="LeafSense — MobileNetV2 Training")
    acc = evaluate_model(model, test_gen, class_names)

    # Save final model
    model.save(MODEL_PATH)
    print(f"\n✅ Model saved → {MODEL_PATH}")
    print(f"   Final test accuracy: {acc*100:.2f}%")
    print("\nTo use in the Flask app, run:  python app.py\n")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LeafSense plant disease model")
    parser.add_argument("--data",    default="dataset", help="Path to dataset folder")
    parser.add_argument("--epochs",  type=int, default=15, help="Total training epochs")
    parser.add_argument("--batch",   type=int, default=32, help="Batch size")
    parser.add_argument("--no-finetune", action="store_true", help="Skip fine-tuning phase")
    parser.add_argument(
        "--cache",
        default="",
        help="Dataset cache: '' (none), 'mem' (RAM), or a file path for disk cache",
    )
    args = parser.parse_args()

    if not os.path.exists(args.data):
        print(f"✗ Dataset folder not found: {args.data}")
        print("  Download PlantVillage from: https://www.kaggle.com/emmarex/plantdisease")
        print("  Expected structure:")
        print("    dataset/train/<ClassName>/image.jpg")
        print("    dataset/val/<ClassName>/image.jpg")
        print("    dataset/test/<ClassName>/image.jpg")
        print("  OR (common download):")
        print("    dataset/<ClassName>/image.jpg")
        print("  OR (your current download):")
        print("    dataset/train/<ClassName>/image.jpg")
        print("    dataset/val/<ClassName>/image.jpg   (we will split val into val+test)")
        exit(1)

    cache_opt = False
    if isinstance(args.cache, str) and args.cache.strip():
        if args.cache.strip().lower() in ("mem", "memory", "ram"):
            cache_opt = True
        else:
            cache_opt = args.cache.strip()

    train(args.data, args.epochs, args.batch, not args.no_finetune, cache=cache_opt)
