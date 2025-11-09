import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint
import os

# ---- Paths ----
train_dir = 'data/Training'
test_dir = 'data/Testing'

# ---- Check dataset paths ----
if not os.path.exists(train_dir) or not os.path.exists(test_dir):
    print("❌ Dataset not found! Please place 'Training/' and 'Testing/' inside 'data/' folder.")
    exit()

# ---- Data preprocessing ----
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

test_data = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# ---- Build CNN Model ----
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(4, activation='softmax')  # 4 classes
])

# ---- Compile ----
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# ---- Checkpoint to save best model ----
os.makedirs('models', exist_ok=True)
checkpoint = ModelCheckpoint('models/brain_tumor_model.h5', monitor='val_accuracy', save_best_only=True)

# ---- Train the model ----
history = model.fit(
    train_data,
    validation_data=test_data,
    epochs=10,
    callbacks=[checkpoint]
)

print("\n✅ Training complete! Model saved to 'models/brain_tumor_model.h5'")
