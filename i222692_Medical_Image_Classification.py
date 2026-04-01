import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_score,
    recall_score,
    f1_score
)

from tensorflow.keras.applications import VGG16, ResNet50
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.layers import GlobalAveragePooling2D




# ================= Dataset Path =================
DATASET_PATH = os.path.join(os.getcwd(), "chest_xray")

# ================= Hyperparameters =================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.00007
DROPOUT_RATE = 0.4
L2_LAMBDA = 0.001
EARLY_STOPPING_PATIENCE = 5

# ================= Data Generators =================

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=12,
    zoom_range=0.15,
    horizontal_flip=True,
    width_shift_range=0.05,
    height_shift_range=0.05
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, "train"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

val_generator = val_test_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, "val"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

test_generator = val_test_datagen.flow_from_directory(
    os.path.join(DATASET_PATH, "test"),
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

# ================= Display Sample Training Images =================
def show_sample_images(generator):
    images, labels = next(generator)
    class_names = list(generator.class_indices.keys())

    plt.figure(figsize=(10, 10))
    for i in range(9):
        plt.subplot(3, 3, i+1)
        plt.imshow(images[i])
        plt.title(class_names[int(labels[i])])
        plt.axis("off")
    plt.suptitle("Sample Training Images")
    plt.show()

show_sample_images(train_generator)


# ================= Custom CNN =================
def build_custom_cnn():
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu',
                      kernel_regularizer=regularizers.l2(L2_LAMBDA),
                      input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.MaxPooling2D(2,2),

        layers.Conv2D(64, (3,3), activation='relu',
                      kernel_regularizer=regularizers.l2(L2_LAMBDA)),
        layers.MaxPooling2D(2,2),

        layers.Conv2D(128, (3,3), activation='relu',
                      kernel_regularizer=regularizers.l2(L2_LAMBDA)),
        layers.MaxPooling2D(2,2),

        layers.Flatten(),
        layers.Dense(256, activation='relu',
                     kernel_regularizer=regularizers.l2(L2_LAMBDA)),
        layers.Dropout(DROPOUT_RATE),

        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

    return model

custom_model = build_custom_cnn()
custom_model.summary()


# ================= Training =================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=EARLY_STOPPING_PATIENCE,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "best_custom_model.keras",
    save_best_only=True
)

history = custom_model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=[early_stop, checkpoint]
)

# ================= Evaluation Metrics =================
print("\n================ MODEL EVALUATION ================\n")

# Evaluate on test set
test_loss, test_acc, keras_auc = custom_model.evaluate(test_generator, verbose=0)

# Predictions
y_pred_prob = custom_model.predict(test_generator)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()
y_true = test_generator.classes

# a) Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(5,5))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

# b) Accuracy
accuracy = test_acc

# c) Precision & Recall
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)

# d) F1-Score
f1 = f1_score(y_true, y_pred)

# e) AUC-ROC
fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0,1], [0,1], linestyle='--')
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()


# ================= Training Curves =================
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend()
plt.title("Training Vs Accuracy Curve")
plt.show()

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.legend()
plt.title("Loss Curve")
plt.show()


# ================= Print Final Metrics Clearly =================
print("Evaluation Metrics:")
print(f"Accuracy   : {accuracy:.4f}")
print(f"Precision  : {precision:.4f}")
print(f"Recall     : {recall:.4f}")
print(f"F1-Score   : {f1:.4f}")
print(f"AUC-ROC    : {roc_auc:.4f}")


# ================= Display Predictions =================
def show_predictions(model, generator):
    images, labels = next(generator)
    class_names = list(generator.class_indices.keys())

    preds = model.predict(images)
    preds_classes = (preds > 0.5).astype(int).flatten()

    plt.figure(figsize=(10, 10))
    for i in range(9):
        plt.subplot(3, 3, i+1)
        plt.imshow(images[i])
        true_label = class_names[int(labels[i])]
        pred_label = class_names[int(preds_classes[i])]
        confidence = preds[i][0]

        plt.title(f"T: {true_label}\nP: {pred_label} ({confidence:.2f})")
        plt.axis("off")

    plt.suptitle("Model Predictions")
    plt.show()

# Show predictions on test data
show_predictions(custom_model, test_generator)


# ================= Model Builder =================
def build_pretrained_model(model_name):
    if model_name == "VGG16":
        base_model = VGG16(weights='imagenet', include_top=False,
                           input_shape=(IMG_SIZE, IMG_SIZE, 3))
        preprocess_func = vgg_preprocess

    elif model_name == "ResNet50":
        base_model = ResNet50(weights='imagenet', include_top=False,
                              input_shape=(IMG_SIZE, IMG_SIZE, 3))
        preprocess_func = resnet_preprocess

    base_model.trainable = False  # Freeze base model

    model = models.Sequential([
        base_model,
        GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(1, activation='sigmoid')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )

    return model, preprocess_func


# ================= Train & Evaluate Pretrained Models =================
pretrained_models = ["VGG16", "ResNet50"]

results = {}

# Store ROC curves for combined plotting
roc_curves = {}

for model_name in pretrained_models:
    print(f"\n================ Training {model_name} ================\n")

    model, preprocess_function = build_pretrained_model(model_name)

    # Generators
    train_pretrained_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_function,
        rotation_range=12,
        zoom_range=0.15,
        horizontal_flip=True,
        width_shift_range=0.05,
        height_shift_range=0.05
    )

    val_test_pretrained_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_function
    )

    train_pretrained_gen = train_pretrained_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, "train"),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary'
    )

    val_pretrained_gen = val_test_pretrained_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, "val"),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary'
    )

    test_pretrained_gen = val_test_pretrained_datagen.flow_from_directory(
        os.path.join(DATASET_PATH, "test"),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        shuffle=False
    )

    model.fit(
        train_pretrained_gen,
        epochs=EPOCHS,
        validation_data=val_pretrained_gen,
        callbacks=[early_stop],
        verbose=1
    )

    # ================= Evaluation =================
    loss, acc, auc_metric = model.evaluate(test_pretrained_gen, verbose=0)

    y_pred_prob = model.predict(test_pretrained_gen)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    y_true = test_pretrained_gen.classes

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc_value = auc(fpr, tpr)

    # Store for final comparison
    results[model_name] = {
        "Accuracy": acc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "AUC": roc_auc_value
    }

    roc_curves[model_name] = (fpr, tpr)

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
    plt.title(f"{model_name} Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.show()


# ================= Add Custom CNN to Results =================
results["Custom CNN"] = {
    "Accuracy": accuracy,
    "Precision": precision_score(y_true, y_pred),
    "Recall": recall_score(y_true, y_pred),
    "F1": f1_score(y_true, y_pred),
    "AUC": roc_auc
}

roc_curves["Custom CNN"] = (fpr, tpr)


# ================= Final Detailed Comparison Table =================
print("\n================ FINAL DETAILED COMPARISON ================\n")

print(f"{'Model':<15} {'Acc':<8} {'Prec':<8} {'Recall':<8} {'F1':<8} {'AUC':<8}")
print("-" * 60)

for model_name, metrics in results.items():
    print(f"{model_name:<15} "
          f"{metrics['Accuracy']:<8.4f} "
          f"{metrics['Precision']:<8.4f} "
          f"{metrics['Recall']:<8.4f} "
          f"{metrics['F1']:<8.4f} "
          f"{metrics['AUC']:<8.4f}")


# ================= Combined ROC Curve =================
plt.figure()

for model_name, (fpr_vals, tpr_vals) in roc_curves.items():
    auc_score = results[model_name]["AUC"]
    plt.plot(fpr_vals, tpr_vals, label=f"{model_name} (AUC={auc_score:.3f})")

plt.plot([0,1], [0,1], linestyle='--')
plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()