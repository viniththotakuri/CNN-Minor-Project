# importing the libraries
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import sys

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Flatten, Dense
from PIL import Image

# cnn image classification
def train_cnn():
    tf.keras.utils.set_random_seed(42)
    
    # loading MNIST dataset
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    print("Training images:", x_train.shape)
    print("Training labels:", y_train.shape)
    print("Testing images:", x_test.shape)
    print("Testing labels:", y_test.shape)

    # visualizing first 10 images
    plt.figure(figsize=(12, 5))

    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_train[i], cmap='gray')
        plt.title(f"Label: {y_train[i]}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

    # preprocessing
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    x_train = x_train.reshape(-1, 28, 28, 1)
    x_test = x_test.reshape(-1, 28, 28, 1)

    print("Training shape:", x_train.shape)
    print("Testing shape:", x_test.shape)

    # creating CNN model
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPool2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPool2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])

    model.summary()

    # compiling model
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # training
    history = model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=64,
        validation_split=0.1
    )

    # evaluation
    test_loss, test_accuracy = model.evaluate(x_test, y_test)

    print("Test Loss:", test_loss)
    print("Test Accuracy:", test_accuracy * 100, "%")

    # training performance graphs
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.show()

    # actual vs predicted
    predictions = model.predict(x_test[:10])
    predicted_labels = np.argmax(predictions, axis=1)

    for i in range(10):
        print(
            "Actual:", y_test[i],
            "| Predicted:", predicted_labels[i]
        )

    # visualizing predictions
    plt.figure(figsize=(12, 5))

    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_test[i].reshape(28, 28), cmap='gray')
        plt.title(
            f"Actual: {y_test[i]}\nPredicted: {predicted_labels[i]}"
        )
        plt.axis('off')

    plt.tight_layout()
    plt.show()

    # incorrect predictions
    all_predictions = model.predict(x_test)
    predicted_classes = np.argmax(all_predictions, axis=1)

    incorrect_indices = np.where(predicted_classes != y_test)[0]

    print("Total incorrect:", len(incorrect_indices))
    print("Total correct:", len(y_test) - len(incorrect_indices))

    # visualizing incorrect predictions
    plt.figure(figsize=(12, 6))

    for i in range(min(10, len(incorrect_indices))):
        index = incorrect_indices[i]

        plt.subplot(2, 5, i + 1)
        plt.imshow(x_test[index].reshape(28, 28), cmap='gray')
        plt.title(
            f"Actual: {y_test[index]}\nPredicted: {predicted_classes[index]}"
        )
        plt.axis('off')

    plt.tight_layout()
    plt.show()

# streamlit application
@st.cache_resource
def load_model():
    tf.keras.utils.set_random_seed(42)
    
    # load MNIST dataset
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # preprocessing
    x_train = x_train.astype("float32") / 255.0
    x_train = x_train.reshape(-1, 28, 28, 1)

    # create CNN
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPool2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPool2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(10, activation='softmax')
    ])

    # compile
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # train
    model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=64,
        validation_split=0.1,
        verbose=0
    )

    return model

def run_streamlit_app():
    st.set_page_config(
        page_title="Handwritten Digit Recognition",
        page_icon="🔢",
        layout="centered"
    )
    st.title("🔢 Handwritten Digit Recognition")
    st.markdown(
        """
        ### CNN-Based Image Classification

        Upload a handwritten digit image (0–9).
        Our Convolutional Neural Network will recognize
        the digit and display its prediction confidence.
        """
    )
    st.divider()
    
    try:
        model = load_model()
    except Exception as e:
        st.error(f"Unable to load or train the CNN model: {e}")
        return

    uploaded_file = st.file_uploader(
        "Upload a digit image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:
        try :
            # image preprocessing
            image = Image.open(uploaded_file).convert("L")
            image = image.resize((28, 28))
        except Exception:
            st.error("Invalid image! Please upload a valid PNG or JPG image.")
            return

        st.image(
            image,
            caption="Uploaded Image",
            width=200
        )

        image_array = np.array(image)
        
        if np.std(image_array) < 10:
            st.warning("The uploaded image appears blank. Please upload a handwritten digit.")
            return
        
        # background conversion
        border = np.concatenate([
            image_array[0, :],
            image_array[-1, :],
            image_array[:, 0],
            image_array[:, -1]
        ])

        if np.mean(border) > 127:
            image_array = 255 - image_array

        # normalization
        image_array = image_array.astype("float32") / 255.0

        # reshaping
        image_array = image_array.reshape(1, 28, 28, 1)

        st.image(
            image_array.squeeze(),
            caption="Processed Image Given to CNN",
            clamp=True
        )

        # prediction
        if st.button("Predict Digit"):
            prediction = model.predict(image_array)
            predicted_digit = np.argmax(prediction)
            confidence = np.max(prediction) * 100
            st.divider()
            st.subheader("Prediction Result")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Predicted Digit", predicted_digit)
            with col2:
                st.metric("Confidence", f"{confidence:.2f}%")
                st.progress(float(confidence / 100))
                
# execution control

if __name__ == "__main__":
    if "--train" in sys.argv:
        train_cnn()
    else:
        run_streamlit_app()
