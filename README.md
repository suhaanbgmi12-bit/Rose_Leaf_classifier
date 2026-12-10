# Rose Leaf Health Classification Using AI and Convolutional Neural Networks (CNN)

## 1. Project Introduction
This academic project classifies **original photographs of Rose (*Rosa* species) leaves** into two visible health categories:
- **Healthy** (clean green leaves and healthy young reddish-purple rose flush without spots or lesions)
- **Unhealthy** (leaves showing visible necrosis, dark spots, powdery white coating, tip burn, chlorotic blotches, or dried tissue)

The goal is to build a clean, beginner-friendly, reproducible deep learning pipeline—without using any external or downloaded leaf images—that can be demonstrated live to college faculty via both a Jupyter Notebook and a Streamlit web application.

> **Scope Disclaimer:** The labels **Healthy** and **Unhealthy** describe the *visible condition* of a leaf photograph only. Model predictions are not a confirmed pathological disease diagnosis.

---

## 2. Project File Structure

```text
Rose_Leaf_Health_Classification/
├── Dataset/
│   ├── Healthy/                         # Curated healthy Rose leaf images (115 images)
│   ├── Unhealthy/                       # Curated unhealthy Rose leaf images (84 images)
│   ├── Uncertain/                       # Blurry / plain-yellow / ambiguous images kept separate (14 images)
│   ├── Excluded_Duplicates_and_Proof/   # 10 exact MD5 duplicates + 1 geo-tagged map proof copy (11 files)
│   └── dataset_inventory.csv            # Complete image-by-image inventory, labels, blur & group IDs
├── Notebooks/
│   └── Rose_Leaf_CNN.ipynb              # Interactive end-to-end executable Jupyter Notebook
├── Source_Code/
│   ├── train_model.py                   # Leak-free CNN training & evaluation script
│   └── predict.py                       # Command-line script to test new leaf images
├── Web_App/
│   └── app.py                           # Streamlit web app for live leaf upload & prediction
├── Models/
│   └── rose_leaf_model.keras            # Saved trained Keras CNN model
├── Results/
│   ├── accuracy_graph.png               # Training vs. validation accuracy curve
│   ├── loss_graph.png                   # Training vs. validation loss curve
│   ├── confusion_matrix.png             # Test set confusion matrix
│   ├── dataset_splits.csv               # Exact train / val / test split manifest
│   ├── metrics_summary.json             # Actual recorded metrics & training details
│   └── prediction_results/              # Annotated sample test predictions
├── Reports/
│   ├── Rose_Leaf_Project_Report.docx    # College-format project report (DOCX)
│   └── Rose_Leaf_Project_Report.pdf     # College-format project report (PDF)
├── requirements.txt                     # Python package dependencies
└── README.md                            # Complete beginner-friendly documentation
```

---

## 3. Technologies Used & Why Each Library Is Used

| Library | Why It Is Used |
| :--- | :--- |
| **Python 3.11+** | Core programming language connecting data preparation, CNN training, evaluation, and the web interface. |
| **TensorFlow & Keras** | Deep learning framework used to define the CNN layers, augment training images, compile, train, and save the `.keras` model. |
| **NumPy** | Converts loaded leaf images into numerical pixel arrays (`160 × 160 × 3`), normalizes pixel values (`0–1`), and handles vectorized math. |
| **Pandas** | Reads `dataset_inventory.csv`, filters curated classes, tracks `leaf_group_id` splits, and exports split manifests. |
| **Pillow (PIL)** | Safely opens `.jpg` photographs, fixes camera EXIF orientation (`exif_transpose`), converts images to RGB, and resizes them. |
| **Scikit-learn** | Performs `StratifiedGroupKFold` splitting (preventing same-leaf data leakage), computes balanced class weights, and calculates Precision, Recall, F1-score, and the Confusion Matrix. |
| **Matplotlib** | Plots training/validation accuracy and loss curves, confusion matrix heatmaps, and annotated sample prediction visuals. |
| **Streamlit** | Builds a clean, interactive browser-based web app where users can upload a Rose leaf photo and view predictions live. |
| **python-docx / Jupyter** | Supports executable notebook workflows (`.ipynb`) and formatted academic report generation (`.docx`). |

---

## 4. Dataset Organization & Data Leakage Prevention

- **Raw Source Inspection:** All **224** files in `Rose_Photos/` were inspected for exact duplicates, geo-tagged map screenshots, sharpness (Laplacian variance), and visible leaf condition.
- **Duplicates & Non-Leaf Proof Removed:** **10** exact MD5 duplicates (`photo_91`–`photo_100` matching `photo_1`–`photo_10`) and **1** copy of the geo-tagged plant overview photo (`photo_24`) were placed in `Excluded_Duplicates_and_Proof/` so they never inflate accuracy.
- **Uncertain Images Kept Separate:** **14** images (5 blurry/soft-focus captures, 2 plain yellow senescence leaves without spots, and 7 faint dust/minor-mark leaves) were separated into `Dataset/Uncertain/` for manual review rather than guessing labels.
- **Retained Curated Dataset:** **199** clean, unique leaf images (**115 Healthy**, **84 Unhealthy**).
- **Preventing Data Leakage:** Multiple angles of the same physical leaf/twig share the same `leaf_group_id` in `dataset_inventory.csv`. `StratifiedGroupKFold` keeps all images of the same leaf strictly in the same split (Training, Validation, or Testing).
- **Training-Only Augmentation:** Random flips, slight rotation, zoom, and contrast adjustments are applied **only** to the training split so validation and testing reflect untouched original photographs.

---

## 5. Understanding CNNs in Simple Language

Think of a **Convolutional Neural Network (CNN)** as an automated visual inspector that learns patterns directly from pixel grids:

- **Input Layer:** Receives each resized RGB leaf image (`160 × 160 × 3`, where `3` stands for Red, Green, and Blue color channels) with pixel values normalized between `0` and `1` (rescaled inside the model for the `MobileNetV2` feature extractor).
- **Convolution Layer (`MobileNetV2` + `Conv2D`):** Uses pretrained `MobileNetV2` depthwise-separable convolutional feature maps followed by a trainable `Conv2D(128, 3×3)` layer that specializes in Rose leaf spots, powdery coatings, discoloration, and healthy textures.
- **Batch Normalization & Activation (`ReLU`):** `ReLU` keeps positive feature responses and sets negative values to zero, helping the network learn non-linear patterns; Batch Normalization stabilizes training on small datasets.
- **Pooling Layer (`MaxPooling2D`):** Shrinks each feature map by taking the strongest signal in every `2 × 2` patch. This reduces computation, prevents overfitting, and makes the network focus on *whether* a spot or healthy texture is present rather than its exact pixel coordinate.
- **Flatten Layer:** Unrolls the final 2D feature maps into a single 1D list of numbers (feature vector) so standard classification layers can combine all extracted visual clues.
- **Dense Layer (`Dense`) & Dropout:** A fully connected layer (`64` neurons) weighs all extracted features together to distinguish healthy vs. unhealthy patterns, while `Dropout` randomly turns off a fraction of neurons during training to reduce memorization.
- **Output Layer (`Sigmoid`):** Produces a single probability between `0` and `1`. Values `< 0.5` predict **Healthy**; values `>= 0.5` predict **Unhealthy**.
- **Optimizer (`Adam`):** Adjusts the network's filter weights step-by-step during training using adaptive learning rates so errors shrink smoothly.
- **Loss Function (`Binary Cross-Entropy`):** Measures how far the predicted probability is from the true label (`0` or `1`). Lower loss means more confident, accurate predictions.

---

## 6. How to Setup & Run the Project

### Step 1: Install Dependencies
```bash
cd Rose_Leaf_Health_Classification
pip install -r requirements.txt
```

### Step 2: Train the CNN Model
```bash
python Source_Code/train_model.py
```
This script loads `Dataset/dataset_inventory.csv`, performs leak-free group splitting, trains the CNN on CPU, saves the best model to `Models/rose_leaf_model.keras`, and writes all plots and metrics to `Results/`.

### Step 3: Execute the Jupyter Notebook
```bash
jupyter notebook Notebooks/Rose_Leaf_CNN.ipynb
```
Open `Rose_Leaf_CNN.ipynb` and choose **Kernel -> Restart & Run All** to step through dataset inspection, preprocessing, training, and evaluation interactively.

### Step 4: Test a New Rose Leaf Photograph (CLI)
```bash
python Source_Code/predict.py "Dataset/Healthy/photo_14_2026-12-08_17-45-25.jpg"
```

### Step 5: Run the Streamlit Web Application
```bash
streamlit run Web_App/app.py
```
Open the local URL printed in the terminal (usually `http://localhost:8501`), upload any Rose leaf image, and view the predicted label, confidence score, class probabilities, and disclaimer.

---

## 7. How to Understand the Model Results

- **Training Accuracy:** How accurately the model classifies the training images it learned from.
- **Validation Accuracy:** Accuracy on unseen validation leaves used to select the best checkpoint and avoid overfitting.
- **Testing Accuracy:** Final unbiased accuracy on held-out test leaves never seen during training or tuning.
- **Precision (`Unhealthy` as positive class):** Out of all leaves predicted as *Unhealthy*, what percentage actually were *Unhealthy* (low false alarms).
- **Recall (`Unhealthy` as positive class):** Out of all truly *Unhealthy* leaves, what percentage the model successfully caught (low missed unhealthy leaves).
- **F1-Score:** The harmonic mean of Precision and Recall, balancing false alarms and missed detections.
- **Confusion Matrix:** A `2 × 2` table showing True Healthy, False Unhealthy, False Healthy, and True Unhealthy counts on the test set.
- **Accuracy & Loss Graphs:** Help verify healthy learning—if training accuracy rises while validation loss stays low and stable, the model generalizes well without severe overfitting.
