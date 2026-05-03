import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np

(cats_dogs_train, cats_dogs_val), _ = tfds.load(
    'cats_vs_dogs',
    split=['train[:80%]', 'train[80%:]'],
    as_supervised=True,
    with_info=True
)

horses = tfds.load('horses_or_humans', split='train', as_supervised=True)
beans = tfds.load('rock_paper_scissors', split='train', as_supervised=True)

def preprocess_cat_dog(image, label):
    image = tf.image.resize(image, [150, 150])
    image = image / 255.0
    # 0 = cat, 1 = dog (already labeled this way)
    return image, label

def preprocess_other(image, label):
    image = tf.image.resize(image, [150, 150])
    image = image / 255.0
    # Label 2 = other
    return image, tf.constant(2, dtype=tf.int64)

# Preprocess all datasets
cats_dogs_train = cats_dogs_train.map(preprocess_cat_dog)
cats_dogs_val = cats_dogs_val.map(preprocess_cat_dog)
horses = horses.map(preprocess_other).take(500)
beans = beans.map(preprocess_other).take(500)

# Combine datasets
train_data = cats_dogs_train.concatenate(horses).concatenate(beans)
train_data = train_data.shuffle(1000).batch(32).prefetch(1)
val_data = cats_dogs_val.batch(32).prefetch(1)

# Load MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(150, 150, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

# Build model with 3 outputs now
model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(3, activation='softmax')  # 3 classes now
])

# Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',  # For 3 classes
    metrics=['accuracy']
)

# Train
model.fit(train_data, epochs=5, validation_data=val_data)

# Save
model.save('cat_dog_model.h5')
print("Model saved!")
