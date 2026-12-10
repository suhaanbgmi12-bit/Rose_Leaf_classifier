"""Train a binary CNN classifier for Rose leaf health (Healthy vs. Unhealthy).

Uses only the curated original photographs in Dataset/Healthy and
Dataset/Unhealthy, prevents data leakage via group-aware splitting on
`leaf_group_id` from Dataset/dataset_inventory.csv, applies data augmentation
strictly to the training split, saves the trained model, and exports real
evaluation metrics, plots, and sample test predictions.
"""

from __future__ import annotations

import csv
import json
import os
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Reproducibility seeds
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Paths relative to Rose_Leaf_Health_Classification/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "Dataset"
INVENTORY_CSV = DATASET_DIR / "dataset_inventory.csv"
MODELS_DIR = PROJECT_ROOT / "Models"
RESULTS_DIR = PROJECT_ROOT / "Results"
PRED_RESULTS_DIR = RESULTS_DIR / "prediction_results"

# Configuration
IMG_SIZE = (160, 160)
BATCH_SIZE = 16
EPOCHS = 35
LEARNING_RATE = 5e-4
CLASS_NAMES = ["Healthy", "Unhealthy"]  # 0 = Healthy, 1 = Unhealthy (positive class)


def load_curated_records() -> pd.DataFrame:
    """Load curated Healthy and Unhealthy rows from dataset_inventory.csv."""
    df = pd.read_csv(INVENTORY_CSV)
    curated = df[df["folder"].isin(CLASS_NAMES)].copy()
    curated["label_idx"] = curated["folder"].map({"Healthy": 0, "Unhealthy": 1})
    curated["filepath"] = curated.apply(
        lambda r: str(DATASET_DIR / r["folder"] / r["filename"]), axis=1
    )
    return curated.reset_index(drop=True)


def split_by_leaf_group(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split dataset into train (~70%), val (~15%), and test (~15%) without group leakage."""
    sgkf_test = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
    train_val_idx, test_idx = next(
        sgkf_test.split(df, df["label_idx"], groups=df["leaf_group_id"])
    )
    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    sgkf_val = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(
        sgkf_val.split(
            train_val_df, train_val_df["label_idx"], groups=train_val_df["leaf_group_id"]
        )
    )
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    # Verify zero group overlap across splits
    g_train = set(train_df["leaf_group_id"])
    g_val = set(val_df["leaf_group_id"])
    g_test = set(test_df["leaf_group_id"])
    assert g_train.isdisjoint(g_val), "Group leakage between train and val!"
    assert g_train.isdisjoint(g_test), "Group leakage between train and test!"
    assert g_val.isdisjoint(g_test), "Group leakage between val and test!"

    return train_df, val_df, test_df


def load_and_preprocess_images(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Load images with EXIF orientation fix, resize to IMG_SIZE, and normalize to [0, 1]."""
    images = []
    for path in df["filepath"]:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            images.append(arr)
    return np.stack(images, axis=0), df["label_idx"].to_numpy(dtype=np.int32)


def build_cnn_model() -> keras.Model:
    """Build a MobileNetV2-backed CNN with Conv2D, MaxPooling2D, Flatten, and Dense head."""
    reg = keras.regularizers.l2(1e-4)
    base_model = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_layer")
    x = layers.Rescaling(2.0, offset=-1.0, name="mobilenet_rescale")(inputs)
    x = base_model(x, training=False)
    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu", kernel_regularizer=reg, name="conv_head")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_head")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dropout(0.4, name="dropout_1")(x)
    x = layers.Dense(64, activation="relu", kernel_regularizer=reg, name="dense_1")(x)
    x = layers.Dropout(0.3, name="dropout_2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output_layer")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="RoseLeafCNN")


def build_train_dataset(x_train: np.ndarray, y_train: np.ndarray) -> tf.data.Dataset:
    """Create tf.data.Dataset with augmentation applied strictly to training images."""
    aug_pipeline = keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", seed=SEED),
            layers.RandomRotation(0.12, seed=SEED),
            layers.RandomZoom(0.1, seed=SEED),
            layers.RandomContrast(0.1, seed=SEED),
        ],
        name="train_augmentation",
    )
    ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    ds = ds.shuffle(buffer_size=len(x_train), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH_SIZE)
    ds = ds.map(
        lambda x, y: (tf.clip_by_value(aug_pipeline(x, training=True), 0.0, 1.0), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


def save_training_plots(history: keras.callbacks.History) -> None:
    """Save accuracy and loss curves to Results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    epochs_range = range(1, len(history.history["accuracy"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, history.history["accuracy"], marker="o", markersize=3, label="Training Accuracy")
    plt.plot(epochs_range, history.history["val_accuracy"], marker="s", markersize=3, label="Validation Accuracy")
    plt.title("Training and Validation Accuracy (Rose Leaf CNN)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0.0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "accuracy_graph.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, history.history["loss"], marker="o", markersize=3, label="Training Loss")
    plt.plot(epochs_range, history.history["val_loss"], marker="s", markersize=3, label="Validation Loss")
    plt.title("Training and Validation Loss (Rose Leaf CNN)")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "loss_graph.png", dpi=200)
    plt.close()


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Plot and save the test set confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        title="Confusion Matrix (Test Set)",
        ylabel="Actual Label",
        xlabel="Predicted Label",
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                fontsize=14,
                fontweight="bold",
                color="white" if cm[i, j] > thresh else "black",
            )
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=200)
    plt.close()
    return cm


def save_sample_predictions(
    test_df: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray
) -> list[dict]:
    """Save individual annotated test predictions and a summary grid."""
    PRED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for f in PRED_RESULTS_DIR.glob("*.png"):
        f.unlink()

    records = []
    # Pick up to 6 diverse samples (both Healthy and Unhealthy, including any errors if present)
    healthy_indices = [i for i, y in enumerate(y_true) if y == 0]
    unhealthy_indices = [i for i, y in enumerate(y_true) if y == 1]
    selected = healthy_indices[:3] + unhealthy_indices[:3]

    for rank, idx in enumerate(selected, 1):
        row = test_df.iloc[idx]
        actual = CLASS_NAMES[int(y_true[idx])]
        pred = CLASS_NAMES[int(y_pred[idx])]
        prob_unhealthy = float(y_prob[idx])
        confidence = prob_unhealthy if pred == "Unhealthy" else (1.0 - prob_unhealthy)

        with Image.open(row["filepath"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            plt.figure(figsize=(4.5, 5.2))
            plt.imshow(im)
            plt.axis("off")
            color = "green" if actual == pred else "red"
            plt.title(
                f"{row['filename']}\nActual: {actual} | Predicted: {pred}\nConfidence: {confidence * 100:.2f}%",
                fontsize=10,
                color=color,
            )
            plt.tight_layout()
            out_img = PRED_RESULTS_DIR / f"sample_test_{rank}_{row['filename']}.png"
            plt.savefig(out_img, dpi=150)
            plt.close()

        records.append(
            {
                "filename": row["filename"],
                "actual_label": actual,
                "predicted_label": pred,
                "confidence_pct": round(confidence * 100, 2),
                "prob_unhealthy": round(prob_unhealthy, 4),
                "correct": bool(actual == pred),
                "image_path": str(out_img.relative_to(PROJECT_ROOT)),
            }
        )

    # Also save a combined 2x3 grid for easy viewing in reports
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5))
    for ax, rec, idx in zip(axes.flat, records, selected):
        with Image.open(test_df.iloc[idx]["filepath"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            ax.imshow(im)
        color = "green" if rec["correct"] else "red"
        ax.set_title(
            f"Actual: {rec['actual_label']}\nPred: {rec['predicted_label']} ({rec['confidence_pct']:.1f}%)",
            fontsize=10,
            color=color,
        )
        ax.axis("off")
    plt.suptitle("Sample Test Set Predictions (Rose Leaf CNN)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PRED_RESULTS_DIR / "sample_predictions_grid.png", dpi=200)
    plt.close()

    return records


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_curated_records()
    print(f"Loaded {len(df)} curated images (Healthy={(df['label_idx']==0).sum()}, Unhealthy={(df['label_idx']==1).sum()})")

    train_df, val_df, test_df = split_by_leaf_group(df)
    print(
        f"Group-safe splits -> Train: {len(train_df)} "
        f"(H={(train_df['label_idx']==0).sum()}, U={(train_df['label_idx']==1).sum()}), "
        f"Val: {len(val_df)} "
        f"(H={(val_df['label_idx']==0).sum()}, U={(val_df['label_idx']==1).sum()}), "
        f"Test: {len(test_df)} "
        f"(H={(test_df['label_idx']==0).sum()}, U={(test_df['label_idx']==1).sum()})"
    )

    # Save split manifest
    split_records = []
    for sname, sdf in [("train", train_df), ("val", val_df), ("test", test_df)]:
        tmp = sdf[["idx", "filename", "folder", "leaf_group_id"]].copy()
        tmp["split"] = sname
        split_records.append(tmp)
    pd.concat(split_records, ignore_index=True).to_csv(
        RESULTS_DIR / "dataset_splits.csv", index=False
    )

    x_train, y_train = load_and_preprocess_images(train_df)
    x_val, y_val = load_and_preprocess_images(val_df)
    x_test, y_test = load_and_preprocess_images(test_df)

    train_ds = build_train_dataset(x_train, y_train)
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(BATCH_SIZE)

    classes = np.array([0, 1])
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight_dict = {0: float(weights[0]), 1: float(weights[1])}
    print("Class weights:", class_weight_dict)

    model = build_cnn_model()
    optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    model_path = MODELS_DIR / "rose_leaf_model.keras"
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=14,
            min_delta=1e-4,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=6,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    t0 = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        shuffle=False,
        verbose=2,
    )
    train_seconds = round(time.time() - t0, 2)

    # Load best saved model and evaluate consistently
    best_model = keras.models.load_model(model_path)

    train_loss, train_acc = best_model.evaluate(x_train, y_train, batch_size=BATCH_SIZE, verbose=0)
    val_loss, val_acc = best_model.evaluate(x_val, y_val, batch_size=BATCH_SIZE, verbose=0)
    test_loss, test_acc = best_model.evaluate(x_test, y_test, batch_size=BATCH_SIZE, verbose=0)

    y_prob = best_model.predict(x_test, batch_size=BATCH_SIZE, verbose=0).ravel()
    y_pred = (y_prob >= 0.5).astype(int)

    precision = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)

    save_training_plots(history)
    cm = save_confusion_matrix(y_test, y_pred)
    sample_preds = save_sample_predictions(test_df, y_test, y_prob, y_pred)

    # Capture model summary text
    summary_lines = []
    best_model.summary(print_fn=summary_lines.append)

    metrics_payload = {
        "image_size": list(IMG_SIZE),
        "batch_size": BATCH_SIZE,
        "max_epochs": EPOCHS,
        "epochs_trained": len(history.history["accuracy"]),
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "loss_function": "binary_crossentropy",
        "positive_class": "Unhealthy (1)",
        "negative_class": "Healthy (0)",
        "training_seconds": train_seconds,
        "dataset_counts": {
            "total_curated": int(len(df)),
            "healthy_total": int((df["label_idx"] == 0).sum()),
            "unhealthy_total": int((df["label_idx"] == 1).sum()),
            "train_total": int(len(train_df)),
            "train_healthy": int((train_df["label_idx"] == 0).sum()),
            "train_unhealthy": int((train_df["label_idx"] == 1).sum()),
            "val_total": int(len(val_df)),
            "val_healthy": int((val_df["label_idx"] == 0).sum()),
            "val_unhealthy": int((val_df["label_idx"] == 1).sum()),
            "test_total": int(len(test_df)),
            "test_healthy": int((test_df["label_idx"] == 0).sum()),
            "test_unhealthy": int((test_df["label_idx"] == 1).sum()),
        },
        "metrics": {
            "training_accuracy": round(float(train_acc), 4),
            "training_loss": round(float(train_loss), 4),
            "validation_accuracy": round(float(val_acc), 4),
            "validation_loss": round(float(val_loss), 4),
            "testing_accuracy": round(float(test_acc), 4),
            "testing_loss": round(float(test_loss), 4),
            "precision_unhealthy": round(float(precision), 4),
            "recall_unhealthy": round(float(recall), 4),
            "f1_score_unhealthy": round(float(f1), 4),
            "confusion_matrix": cm.tolist(),
        },
        "classification_report": classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, digits=4
        ),
        "model_summary": "\n".join(summary_lines),
        "sample_test_predictions": sample_preds,
    }

    with open(RESULTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as fp:
        json.dump(metrics_payload, fp, indent=2)

    print("\n=== FINAL EVALUATION SUMMARY ===")
    print(f"Training Accuracy   : {train_acc * 100:.2f}%")
    print(f"Validation Accuracy : {val_acc * 100:.2f}%")
    print(f"Testing Accuracy    : {test_acc * 100:.2f}%")
    print(f"Precision (Unhealthy): {precision * 100:.2f}%")
    print(f"Recall (Unhealthy)   : {recall * 100:.2f}%")
    print(f"F1-Score (Unhealthy) : {f1 * 100:.2f}%")
    print("Confusion Matrix (rows=Actual [H, U], cols=Pred [H, U]):")
    print(cm)


if __name__ == "__main__":
    main()
