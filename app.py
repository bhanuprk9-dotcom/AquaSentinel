
from pathlib import Path
import json

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR

INPUT_SIZE = 320

st.set_page_config(
    page_title="AquaSentinel",
    page_icon="🌊",
    layout="wide"
)


# --------------------------------------------------
# 2. SEGMENTATION CLASS COLOURS
# --------------------------------------------------

PALETTE = np.array([
    [0, 0, 0],
    [255, 70, 70],
    [30, 180, 75],
    [50, 125, 255],
    [255, 215, 0],
    [180, 80, 220],
    [0, 190, 190],
    [255, 130, 40],
    [220, 80, 130],
    [160, 160, 160],
    [115, 190, 40],
    [30, 150, 210],
    [200, 120, 20],
    [145, 80, 45],
    [0, 210, 170],
    [170, 60, 100],
    [130, 110, 255]
], dtype=np.uint8)


# --------------------------------------------------
# 3. LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    architecture_path = MODEL_DIR / "aquasentinel_unet.json"
    weights_path = MODEL_DIR / "aquasentinel_unet.weights.h5"
    class_path = MODEL_DIR / "class_names.json"

    # Read model architecture
    architecture = json.loads(
        architecture_path.read_text()
    )

    # Remove training-only configuration
    architecture.pop("compile_config", None)

    # Reconstruct model for inference
    model = tf.keras.models.model_from_json(
        json.dumps(architecture)
    )

    # Load trained weights
    model.load_weights(str(weights_path))

    # Load class names
    class_names = json.loads(
        class_path.read_text()
    )

    return model, class_names


# --------------------------------------------------
# 4. IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):

    # Convert image to RGB
    image = image.convert("RGB")

    original = np.asarray(image)

    height, width = original.shape[:2]

    # Preserve aspect ratio
    scale = min(
        INPUT_SIZE / height,
        INPUT_SIZE / width
    )

    resized_h = max(
        1,
        int(round(height * scale))
    )

    resized_w = max(
        1,
        int(round(width * scale))
    )

    # Resize image
    resized = tf.image.resize(
        original,
        [resized_h, resized_w],
        method="bilinear"
    )

    # Normalize pixels
    resized = tf.cast(
        resized,
        tf.float32
    ) / 255.0

    # Calculate centered padding
    top = (INPUT_SIZE - resized_h) // 2
    left = (INPUT_SIZE - resized_w) // 2

    # Apply padding
    padded = tf.image.pad_to_bounding_box(
        resized,
        top,
        left,
        INPUT_SIZE,
        INPUT_SIZE
    )

    # Add batch dimension
    input_tensor = tf.expand_dims(
        padded,
        axis=0
    )

    geometry = (
        top,
        left,
        resized_h,
        resized_w
    )

    return input_tensor, original, geometry


# --------------------------------------------------
# 5. APPLICATION INTERFACE
# --------------------------------------------------

st.title("🌊 AquaSentinel")

st.subheader(
    "Underwater Debris Mapping & Marine-Life Segmentation"
)

st.write(
    "Upload an underwater image to explore semantic "
    "segmentation predictions produced by our U-Net model."
)

st.info(
    "Experimental research prototype. Predictions are "
    "not verified cleanup recommendations."
)


# --------------------------------------------------
# 6. LOAD TRAINED MODEL
# --------------------------------------------------

try:

    model, class_names = load_model()

    st.success(
        "AquaSentinel U-Net model loaded successfully."
    )

except Exception as error:

    st.error(
        f"Could not load model files: {error}"
    )

    st.stop()


# --------------------------------------------------
# 7. IMAGE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload an underwater image",
    type=["jpg", "jpeg", "png"]
)


# --------------------------------------------------
# 8. PREDICTION
# --------------------------------------------------

if uploaded_file is not None:

    try:

        original_image = Image.open(
            uploaded_file
        ).convert("RGB")

        input_tensor, original_array, geometry = (
            preprocess_image(original_image)
        )

        with st.spinner(
            "Generating segmentation prediction..."
        ):

            # Model prediction
            probabilities = model(
                input_tensor,
                training=False
            ).numpy()[0]

            # Obtain predicted class for each pixel
            padded_prediction = np.argmax(
                probabilities,
                axis=-1
            ).astype(np.uint8)

            # Remove artificial padding
            top, left, resized_h, resized_w = geometry

            cropped_prediction = padded_prediction[
                top:top + resized_h,
                left:left + resized_w
            ]

            # Restore original image dimensions
            height, width = original_array.shape[:2]

            prediction = np.asarray(
                Image.fromarray(
                    cropped_prediction
                ).resize(
                    (width, height),
                    resample=Image.Resampling.NEAREST
                )
            )

        # --------------------------------------------------
        # 9. GENERATE COLOURED MASK
        # --------------------------------------------------

        colour_mask = PALETTE[prediction]

        # --------------------------------------------------
        # 10. GENERATE OVERLAY
        # --------------------------------------------------

        overlay = original_array.astype(
            np.float32
        ).copy()

        foreground = prediction > 0

        overlay[foreground] = (
            0.5 * original_array[foreground].astype(
                np.float32
            )
            +
            0.5 * colour_mask[foreground].astype(
                np.float32
            )
        )

        overlay = np.clip(
            overlay,
            0,
            255
        ).astype(np.uint8)

        # --------------------------------------------------
        # 11. DISPLAY RESULTS
        # --------------------------------------------------

        st.divider()

        st.subheader("Segmentation Results")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.image(
                original_array,
                caption="Original Image",
                use_container_width=True
            )

        with col2:

            st.image(
                colour_mask,
                caption="Predicted Segmentation Mask",
                use_container_width=True
            )

        with col3:

            st.image(
                overlay,
                caption="Prediction Overlay",
                use_container_width=True
            )

        # --------------------------------------------------
        # 12. PREDICTED CLASS DISTRIBUTION
        # --------------------------------------------------

        st.divider()

        st.subheader(
            "Predicted Class Distribution"
        )

        unique_ids, counts = np.unique(
            prediction,
            return_counts=True
        )

        total_pixels = prediction.size

        results = []

        for class_id, count in zip(
            unique_ids,
            counts
        ):

            # Exclude background
            if class_id == 0:
                continue

            name = class_names.get(
                str(int(class_id)),
                f"Class {class_id}"
            )

            percentage = (
                count / total_pixels
            ) * 100

            results.append({

                "Predicted Class": name,

                "Pixel Count": int(count),

                "Image Coverage (%)": round(
                    percentage,
                    2
                )

            })

        if results:

            results_df = pd.DataFrame(
                results
            ).sort_values(
                "Pixel Count",
                ascending=False
            )

            total_foreground = sum(
                item["Pixel Count"]
                for item in results
            )

            metric_col1, metric_col2 = st.columns(2)

            metric_col1.metric(
                "Predicted foreground coverage",
                f"{total_foreground / total_pixels * 100:.2f}%"
            )

            metric_col2.metric(
                "Predicted foreground classes",
                len(results)
            )

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "No foreground classes were predicted "
                "for this image."
            )

        # --------------------------------------------------
        # 13. DISCLAIMER
        # --------------------------------------------------

        st.caption(
            "Image coverage represents the percentage of pixels "
            "assigned to each predicted class. These percentages "
            "are not confidence scores."
        )

        st.warning(
            "The model has limited test performance across "
            "several classes. Do not use these predictions "
            "to make real-world cleanup or marine-life "
            "safety decisions."
        )

    except Exception as error:

        st.error(
            f"Image prediction failed: {error}"
        )
