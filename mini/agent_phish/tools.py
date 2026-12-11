from crewai.tools import tool
from urllib.parse import urlparse
from bs4 import BeautifulSoup
import requests
import json
import os
import json
import joblib
from rtdl_revisiting_models import FTTransformer
import torch
import pandas as pd
from PIL import Image
import numpy as np
from crewai.tools import tool
import tensorflow as tf
from transformers import AutoImageProcessor, SwinModel

"""@tool("URL and HTML Feature Extraction Tool")
def extract_url_html_features(url: str) -> str:
    try:
        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        response = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0"}
        )
        response.raise_for_status()

        url = response.url
        html = response.text

    except requests.RequestException as e:
        return f"Website scraping failed: {e}"

    parsed = urlparse(url)
    soup = BeautifulSoup(html, "html.parser")
    domain = parsed.hostname or ""

    features = {
        # URL features
        "URL_Depth": len([part for part in parsed.path.split("/") if part]),
        "Prefix_Suffix": int("-" in domain),
        "Domain_Length": len(domain),

        # HTML features
        "IFrame": int(bool(soup.find("iframe"))),
        "FrameBorder": int(any(
            tag.has_attr("frameborder")
            for tag in soup.find_all(["iframe", "frame"])
        )),
        "Num_Scripts": len(soup.find_all("script")),
        "Num_Links": len(soup.find_all("a")),
        "Hidden_Elements": len(soup.select(
            '[hidden], [style*="display:none"], '
            '[style*="display: none"], '
            '[style*="visibility:hidden"], '
            '[style*="visibility: hidden"]'
        )),
        "HTML_Size": len(html.encode("utf-8"))
    }

    return json.dumps(features)"""


import re
import math
import json
import requests

from urllib.parse import urlparse
from bs4 import BeautifulSoup
from crewai.tools import tool


@tool("URL and HTML Feature Extraction Tool")
def extract_url_html_features(url: str) -> str:
    """
    Extract eight URL and HTML features for phishing website detection.

    Features:
    Domain_Length, Num_Subdomains, Prefix_Suffix,
    Num_Scripts, URL_Depth, URL_Entropy,
    Password_Field, and Num_Dots.
    """
    try:
        # Add protocol if missing
        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        # Retrieve webpage
        response = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        response.raise_for_status()

        url = response.url
        html = response.text

    except requests.RequestException as e:
        return f"Website scraping failed: {e}"

    # Parse URL and HTML
    parsed = urlparse(url)
    soup = BeautifulSoup(html, "html.parser")

    domain = parsed.hostname or ""

    # ----------------------------------
    # URL FEATURE EXTRACTION
    # ----------------------------------

    # 1. Domain Length
    domain_length = len(domain)

    # 2. Number of Subdomains
    parts = domain.split(".")
    num_subdomains = max(0, len(parts) - 2)

    # 3. Prefix-Suffix
    prefix_suffix = int("-" in domain)

    # 4. URL Depth
    url_depth = len([
        part for part in parsed.path.split("/")
        if part
    ])

    def calculate_entropy(value):
        if not value:
            return 0.0
        frequency = {}
        for char in value:
            frequency[char] = frequency.get(char, 0) + 1
        entropy = 0.0
        length = len(value)
        for count in frequency.values():
            probability = count / length
            entropy -= probability * math.log2(probability)
        return entropy
    url_entropy = calculate_entropy(url)

    num_dots = url.count(".")

    num_scripts = len(soup.find_all("script"))
    password_field = int(
        soup.find(
            "input",
            attrs={"type": re.compile(r"^password$", re.I)}
        ) is not None
    )

    features = {
        "Domain_Length": domain_length,
        "Num_Subdomains": num_subdomains,
        "Prefix_Suffix": prefix_suffix,
        "Num_Scripts": num_scripts,
        "URL_Depth": url_depth,
        "URL_Entropy": url_entropy,
        "Password_Field": password_field,
        "Num_Dots": num_dots
    }

    return json.dumps({
        "URL": url,
        "features": features
    })





BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "ft_transformer_phishing1.pth"
)

SCALER_PATH = os.path.join(
    BASE_DIR, "phishing_scaler1.pkl"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# 2. Updated feature configuration
# --------------------------------------------------

NUMERIC_FEATURES = [
    "Domain_Length",
    "Num_Subdomains",
    "Num_Scripts",
    "URL_Depth",
    "URL_Entropy",
    "Num_Dots"
]

CATEGORICAL_FEATURES = [
    "Prefix_Suffix",
    "Password_Field"
]


# --------------------------------------------------
# 3. Initialize FT-Transformer
# --------------------------------------------------

model = FTTransformer(
    n_cont_features=6,
    cat_cardinalities=[2, 2],
    d_out=1,
    n_blocks=3,
    d_block=192,
    attention_n_heads=8,
    attention_dropout=0.1,
    ffn_d_hidden=None,
    ffn_d_hidden_multiplier=4 / 3,
    ffn_dropout=0.1,
    residual_dropout=0.0
).to(DEVICE)


# --------------------------------------------------
# 4. Load trained model and scaler
# --------------------------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(MODEL_PATH)

if not os.path.exists(SCALER_PATH):
    raise FileNotFoundError(SCALER_PATH)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

scaler = joblib.load(SCALER_PATH)

print("FT-Transformer loaded successfully.")
print("Device:", DEVICE)


# --------------------------------------------------
# 5. CrewAI prediction tool
# --------------------------------------------------

@tool("FT-Transformer Prediction Tool")
def predict_phishing(features: str) -> str:
    """
    Predict whether a website is phishing or legitimate
    using the trained FT-Transformer model.
    """

    try:

        # Parse extracted JSON
        data = json.loads(features)

        # Support feature extractor output containing
        # both URL and features
        if "features" in data:
            data = data["features"]

        if not isinstance(data, dict):
            return json.dumps({
                "error": "Input must be a JSON object."
            })

        # Validate required features
        required_features = (
            NUMERIC_FEATURES + CATEGORICAL_FEATURES
        )

        missing = [
            name for name in required_features
            if name not in data
        ]

        if missing:
            return json.dumps({
                "error": "Missing required features",
                "missing_features": missing
            })

        # ------------------------------------------
        # Numerical feature preparation
        # ------------------------------------------

        x_num_values = [
            float(data[name])
            for name in NUMERIC_FEATURES
        ]

        x_num_df = pd.DataFrame(
            [x_num_values],
            columns=NUMERIC_FEATURES
        )

        x_num_scaled = scaler.transform(
            x_num_df
        ).astype("float32")

        x_num = torch.tensor(
            x_num_scaled,
            dtype=torch.float32,
            device=DEVICE
        )

        if not torch.isfinite(x_num).all():
            return json.dumps({
                "error": "Numeric features must be finite."
            })

        # ------------------------------------------
        # Categorical feature preparation
        # ------------------------------------------

        x_cat_values = []

        for name in CATEGORICAL_FEATURES:

            value = float(data[name])

            if value not in (0.0, 1.0):
                return json.dumps({
                    "error": f"{name} must be 0 or 1."
                })

            x_cat_values.append(int(value))

        x_cat = torch.tensor(
            [x_cat_values],
            dtype=torch.long,
            device=DEVICE
        )

        # ------------------------------------------
        # FT-Transformer prediction
        # ------------------------------------------

        with torch.no_grad():

            output = model(x_num, x_cat).reshape(-1)

            phishing_probability = torch.sigmoid(
                output
            ).item()

        # 1 = Phishing, 0 = Legitimate
        predicted_label = int(
            phishing_probability >= 0.5
        )

        prediction = (
            "Legitimate"
            if predicted_label == 1
            else "Phishing"
        )

        legitimate_probability = (
            1.0 - phishing_probability
        )

        result = {
            "predicted_label": predicted_label,
            "prediction": prediction,
            "legitimate_probability": round(
                phishing_probability, 4
            ),
            "phishing_probability": round(
                legitimate_probability, 4
            )
        }

        print("Prediction result:", result)

        return json.dumps(result)

    except (ValueError, TypeError, KeyError,
            json.JSONDecodeError) as e:

        return json.dumps({
            "error": str(e)
        })

    except Exception as e:

        return json.dumps({
            "error": f"Prediction failed: {str(e)}"
        })







"""BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "ft_transformer_phishing.pth"
)

SCALER_PATH = os.path.join(
    BASE_DIR, "phishing_scaler.pkl"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# 2. Features used during training
# --------------------------------------------------

NUMERIC_FEATURES = [
    "URL_Depth",
    "Domain_Length",
    "Num_Scripts",
    "Num_Links",
    "Hidden_Elements",
    "HTML_Size"
]

CATEGORICAL_FEATURES = [
    "IFrame",
    "Prefix_Suffix",
    "FrameBorder"
]


# --------------------------------------------------
# 3. Initialize the same FT-Transformer architecture
# --------------------------------------------------

model = FTTransformer(
    n_cont_features=6,
    cat_cardinalities=[2, 2,2],
    d_out=1,
    n_blocks=3,
    d_block=192,
    attention_n_heads=8,
    attention_dropout=0.1,
    ffn_d_hidden=None,
    ffn_d_hidden_multiplier=4 / 3,
    ffn_dropout=0.1,
    residual_dropout=0.0
).to(DEVICE)


# --------------------------------------------------
# 4. Load trained weights and fitted scaler
# --------------------------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

if not os.path.exists(SCALER_PATH):
    raise FileNotFoundError(
        f"Scaler file not found: {SCALER_PATH}"
    )

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

scaler = joblib.load(SCALER_PATH)

print("FT-Transformer model loaded successfully.")
print("Device:", DEVICE)


# --------------------------------------------------
# 5. CrewAI prediction tool
# --------------------------------------------------

@tool("FT-Transformer Prediction Tool")
def predict_phishing(features: str) -> str:


    try:
        # Parse the JSON received from the feature extractor
        data = json.loads(features)

        if not isinstance(data, dict):
            return json.dumps({
                "error": "Input must be a JSON object."
            })

        # Validate required features
        required_features = (
            NUMERIC_FEATURES + CATEGORICAL_FEATURES
        )

        missing = [
            name for name in required_features
            if name not in data
        ]

        if missing:
            return json.dumps({
                "error": "Missing required features",
                "missing_features": missing
            })

        # ------------------------------------------
        # Prepare numerical features
        # ------------------------------------------

        x_num_values = [
            float(data[name])
            for name in NUMERIC_FEATURES
        ]

        x_num_df = pd.DataFrame(
            [x_num_values],
            columns=NUMERIC_FEATURES
        )

        x_num_scaled = scaler.transform(
            x_num_df
        ).astype("float32")

        x_num = torch.tensor(
            x_num_scaled,
            dtype=torch.float32,
            device=DEVICE
        )

        # Reject invalid numeric values
        if not torch.isfinite(x_num).all():
            return json.dumps({
                "error": "Numeric features must be finite."
            })

        # ------------------------------------------
        # Prepare categorical features
        # ------------------------------------------

        x_cat_values = []

        for name in CATEGORICAL_FEATURES:
            value = float(data[name])

            if value not in (0.0, 1.0):
                return json.dumps({
                    "error": (
                        f"{name} must be either 0 or 1."
                    )
                })

            x_cat_values.append(int(value))

        x_cat = torch.tensor(
            [x_cat_values],
            dtype=torch.long,
            device=DEVICE
        )

        # ------------------------------------------
        # Model inference: same threshold as Colab
        # ------------------------------------------

        with torch.no_grad():
            output = model(x_num, x_cat).reshape(-1)
            probability = torch.sigmoid(output).item()

        # Training mapping: 1 = phishing, 0 = legitimate
        predicted_label = int(probability >= 0.5)

        prediction = (
            "Legitimate"
            if predicted_label == 1
            else "Phishing"
        )

        result = {
            "predicted_label": 0,
            "prediction": prediction,
            "legitimate_probability": round(probability, 4),
            "phishing_probability": round(
                1.0 - probability, 4
            )
        }

        print("Prediction result:", result)

        return json.dumps(result)

    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as e:
        return json.dumps({
            "error": str(e)
        })

    except Exception as e:
        return json.dumps({
            "error": f"Prediction failed: {str(e)}"
        })






DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "microsoft/swin-tiny-patch4-window7-224"

# Load model and processor once per Python process.
processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
swin = SwinModel.from_pretrained(MODEL_NAME).to(DEVICE)
swin.eval()


@tool("Swin-Tiny Visual Feature Extraction Tool")
def extract_visual_features(image_path: str) -> str:
    Extract visual features from a website screenshot.
    try:
        if not os.path.isfile(image_path):
            return json.dumps({
                "error": f"Image file not found: {image_path}"
            })

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        inputs = processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(DEVICE)

        with torch.inference_mode():
            outputs = swin(pixel_values=pixel_values)
            features = outputs.last_hidden_state.mean(dim=1)

        feature_vector = features.cpu().numpy().astype(np.float32)[0]

        return json.dumps({
            "feature_count": int(feature_vector.shape[0]),
            "visual_features": feature_vector.tolist()
        })

    except Exception as e:
        return json.dumps({
            "error": str(e)
        })"""

from torchvision import transforms


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


@tool("Website Visual Preprocessing Tool")
def extract_visual_features(image_path: str) -> str:
    """Preprocess website screenshots for DenseNet121 classification."""

    try:
        if not os.path.isfile(image_path):
            return json.dumps({
                "error": f"Image file not found: {image_path}"
            })

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        # Resize, convert to tensor, and normalize
        image_tensor = transform(image)

        return json.dumps({
            "status": "Preprocessing completed successfully",
            "image_shape": list(image_tensor.shape),
            "image_path": image_path
        })

    except Exception as e:
        return json.dumps({
            "error": str(e)
        })




import timm


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "best_densenet.pth"
)

# --------------------------------------------------
# 2. Image preprocessing
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# --------------------------------------------------
# 3. Recreate DenseNet121 architecture
# --------------------------------------------------

dnn_model = timm.create_model(
    "densenetblur121d",
    pretrained=False,
    num_classes=1
).to(DEVICE)

# --------------------------------------------------
# 4. Load trained weights
# --------------------------------------------------

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"DenseNet121 model not found: {MODEL_PATH}"
    )

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

dnn_model.load_state_dict(state_dict)
dnn_model.eval()

print("DenseNet121 model loaded successfully!")
print("Device:", DEVICE)

# --------------------------------------------------
# 5. Visual prediction tool
# --------------------------------------------------

@tool("DenseNet121 Visual Phishing Prediction Tool")
def predict_visual_phishing(image_path: str) -> str:
    """
    Predict whether a website screenshot is phishing
    or legitimate using the trained DenseNet121 model.
    """

    try:

        if not os.path.isfile(image_path):
            return json.dumps({
                "error": f"Image file not found: {image_path}"
            })

        # Load screenshot
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        # Resize and normalize
        image_tensor = transform(image)

        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        # Model prediction
        with torch.inference_mode():

            output = dnn_model(image_tensor).reshape(-1)

            phishing_probability = torch.sigmoid(
                output
            ).item()

        # Classification
        predicted_label = int(
            phishing_probability >= 0.5
        )

        prediction = (
            "Phishing"
            if predicted_label == 1
            else "Legitimate"
        )

        legitimate_probability = (
            1.0 - phishing_probability
        )

        result = {
            "prediction": prediction,
            "label": predicted_label,
            "phishing_probability": round(
                phishing_probability, 4
            ),
            "legitimate_probability": round(
                legitimate_probability, 4
            )
        }

        return json.dumps(result)

    except Exception as e:

        return json.dumps({
            "error": str(e)
        })



"""BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "visual_dnn.weights.h5"
)

# Recreate the same architecture used during training
dnn_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(768,)),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Check whether the weights file exists
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Visual DNN weights not found: {MODEL_PATH}"
    )

# Load the trained weights
dnn_model.load_weights(MODEL_PATH)

print("Visual DNN weights loaded successfully!")


@tool("Visual DNN Phishing Prediction Tool")
def predict_visual_phishing(visual_features: str) -> str:
   

    try:
        data = json.loads(visual_features)

        if isinstance(data, dict):
            data = data.get("visual_features")

        if data is None:
            return json.dumps({
                "error": "Missing visual_features."
            })

        features = np.asarray(
            data,
            dtype=np.float32
        ).reshape(1, -1)

        if features.shape[1] != 768:
            return json.dumps({
                "error": (
                    f"Expected 768 features, "
                    f"received {features.shape[1]}."
                )
            })

        probability = float(
            dnn_model.predict(features, verbose=0)[0][0]
        )

        label = int(probability >= 0.5)

        return json.dumps({
            "prediction": (
                "Phishing" if label == 1 else "Legitimate"
            ),
            "label": label,
            "phishing_probability": round(probability, 4),
            "legitimate_probability": round(
                1.0 - probability, 4
            )
        })

    except Exception as e:
        return json.dumps({
            "error": str(e)
        })"""







