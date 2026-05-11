import tensorflow as tf

# The path you verified in Step 2
data_path = r"D:\Plant Disease Detection\dataset"

# Parameters
BATCH_SIZE = 32
IMG_SIZE = (224, 224)

# 1. Load the Training Data
train_ds = tf.keras.utils.image_dataset_from_directory(
    data_path,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# 2. Load the Validation Data
val_ds = tf.keras.utils.image_dataset_from_directory(
    data_path,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# 3. List the classes to confirm they match your folders
class_names = train_ds.class_names
print(f"\nSuccessfully loaded {len(class_names)} classes.")
print(f"Class names: {class_names}")

# 4. Performance Tuning
# This prevents the CPU from becoming a bottleneck during training
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

print("\nStep 3 Complete: Data is loaded and buffered!")