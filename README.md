# AquaSentinel

### Underwater Debris Mapping & Marine-Life-Aware Cleanup Triage System

A CNN-based semantic segmentation research prototype using U-Net
and the TrashCan 1.0 underwater dataset.

## Features

- Underwater image upload
- 17-class semantic segmentation
- Colour-coded prediction masks
- Prediction overlays
- Predicted pixel coverage by class

## Model

Architecture: U-Net
Input size: 320 x 320
Output classes: 17 (background + 16 categories)

## Test Performance

- Overall Mean IoU: 0.0942
- Foreground Mean IoU: 0.0435
- Background IoU: 0.9049

Performance is limited across several foreground categories.
This is an experimental research prototype, not a validated
marine cleanup or wildlife-safety system.

## Run locally

Install dependencies:

pip install -r requirements.txt

Start the application:

streamlit run app.py

## Project Structure

app.py
requirements.txt
models/
    aquasentinel_unet.json
    aquasentinel_unet.weights.h5
    class_names.json
    model_metadata.json
reports/
    final_test_results.csv