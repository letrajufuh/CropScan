import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = "/Users/main/Downloads/plantvillage dataset/color"
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR  = os.path.join(RESULTS_DIR, "models")
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")
LOGS_DIR    = os.path.join(RESULTS_DIR, "logs")

for _d in [MODELS_DIR, PLOTS_DIR, LOGS_DIR]:
    os.makedirs(_d, exist_ok=True)

# ─── Dataset ──────────────────────────────────────────────────────────────────
IMAGE_SIZE   = (224, 224)
BATCH_SIZE   = 64          # doubled — Metal GPU handles 64 comfortably
VAL_SPLIT    = 0.15
TEST_SPLIT   = 0.15
RANDOM_SEED  = 42

# ─── Training ─────────────────────────────────────────────────────────────────
EPOCHS        = 30
WARMUP_EPOCHS = 3          # linear LR warmup before cosine decay
LEARNING_RATE = 2e-4       # slightly higher to compensate for larger batch
FINE_TUNE_LR  = 1e-5
FINE_TUNE_AT   = 300       # EfficientNetV2S has ~369 layers; unfreeze top ~69 (conservative)
PHASE1_EPOCHS  = 15        # longer head-only phase → stronger feature projections
DROPOUT_RATE   = 0.4
PATIENCE       = 8
NUM_CLASSES   = 38

# ─── Regularisation / augmentation ───────────────────────────────────────────
LABEL_SMOOTHING = 0.1      # prevents overconfident predictions (~0.3–0.5% gain)
MIXUP_ALPHA     = 0.2      # MixUp interpolation strength (~1% gain over baseline)
USE_MIXUP       = True

# ─── Model identifiers ────────────────────────────────────────────────────────
MODEL_STANDARD  = "efficientnetv2s_standard"
MODEL_OPTIMIZED = "efficientnetv2s_optimized"
MODEL_CNN       = "custom_cnn"

# ─── PlantVillage class labels (38 classes) ───────────────────────────────────
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]
