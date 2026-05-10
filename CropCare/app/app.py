from flask import Flask, render_template, request, redirect, jsonify
from markupsafe import Markup
import os
import numpy as np
import pandas as pd
from utils.disease import disease_dic
from utils.fertilizer import fertilizer_dic
import requests
import config
import pickle
import io
from dotenv import load_dotenv
from bs4 import BeautifulSoup
import base64
import re
import json


try:
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))
except Exception:
    pass

try:
    import google.generativeai as genai  # type: ignore
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or getattr(config, 'gemini_api_key', None)
    gemini_model = None
    if GEMINI_API_KEY:
        genai.configure(api_key=GEMINI_API_KEY)
        preferred = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        for name in [preferred, "gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-flash-002", "gemini-1.5-pro", "gemini-1.0-pro"]:
            try:
                gemini_model = genai.GenerativeModel(name)
                break
            except Exception:
                gemini_model = None
    else:
        gemini_model = None
except Exception as e:
    print(f"Gemini init error: {e}")
    genai = None
    gemini_model = None


# Try to import heavy ML dependencies; allow app to run without them
try:
    import torch
    from torchvision import transforms
    from PIL import Image
    from utils.model import ResNet9
    ML_AVAILABLE = True
except Exception:
    torch = None
    transforms = None
    Image = None
    ResNet9 = None
    ML_AVAILABLE = False

# Register HEIC/HEIF support if available (for iPhone images)
try:
    from pillow_heif import register_heif_opener  # type: ignore
    register_heif_opener()
    print("HEIF support enabled for PIL.")
except Exception:
    pass
try:
    from PIL import ImageFile as _ImageFile
    _ImageFile.LOAD_TRUNCATED_IMAGES = True
except Exception:
    pass

# Load environment variables from the .env file
load_dotenv()

# =============================== LOADING THE TRAINED MODELS =====================================

# Classes for plant disease classification
DEFAULT_DISEASE_CLASSES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 'Grape___Black_rot',
    'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy',
    'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot', 'Peach___healthy',
    'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 'Potato___Early_blight', 'Potato___Late_blight',
    'Potato___healthy', 'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 'Tomato___Early_blight',
    'Tomato___Late_blight', 'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot',
    'Tomato___Spider_mites Two-spotted_spider_mite', 'Tomato___Target_Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
]

# Start with default; may override from file for EfficientNet path
disease_classes = list(DEFAULT_DISEASE_CLASSES)
MODEL_CLASSES = list(disease_classes)

base_dir = os.path.dirname(os.path.abspath(__file__))

# Optional: override labels from file to match training order
try:
    labels_txt = os.path.join(base_dir, 'models', 'disease_classes.txt')
    labels_json = os.path.join(base_dir, 'models', 'disease_classes.json')
    loaded = None
    if os.path.exists(labels_txt):
        with open(labels_txt, 'r', encoding='utf-8') as f:
            loaded = [line.strip() for line in f if line.strip()]
    elif os.path.exists(labels_json):
        import json as _json
        with open(labels_json, 'r', encoding='utf-8') as f:
            data = _json.load(f)
            if isinstance(data, list):
                loaded = [str(x) for x in data]
            elif isinstance(data, dict) and 'classes' in data and isinstance(data['classes'], list):
                loaded = [str(x) for x in data['classes']]
    if loaded and isinstance(loaded, list) and len(loaded) >= 2:
        disease_classes = loaded
        MODEL_CLASSES = list(disease_classes)
        print(f"Loaded {len(disease_classes)} disease classes from file")
except Exception as _e:
    pass

# Friendly label mapping to model classes
def _norm_key(s: str) -> str:
    s = str(s or '').lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())

_FRIENDLY_TO_CLASS = {
    _norm_key('Apple Scab'): 'Apple___Apple_scab',
    _norm_key('Apple Black Rot'): 'Apple___Black_rot',
    _norm_key('Apple Rust'): 'Apple___Cedar_apple_rust',
    _norm_key('Apple Healthy'): 'Apple___healthy',
    _norm_key('Blueberry Healthy'): 'Blueberry___healthy',
    _norm_key('Cherry Powdery Mildew'): 'Cherry_(including_sour)___Powdery_mildew',
    _norm_key('Cherry Healthy'): 'Cherry_(including_sour)___healthy',
    _norm_key('Orange huanglongbing'): 'Orange___Haunglongbing_(Citrus_greening)',
    _norm_key('Corn Gray Leaf Spot'): 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
    _norm_key('Corn Rust'): 'Corn_(maize)___Common_rust_',
    _norm_key('Corn Common Rust'): 'Corn_(maize)___Common_rust_',
    _norm_key('Corn Northern Leaf Blight'): 'Corn_(maize)___Northern_Leaf_Blight',
    _norm_key('Corn Healthy'): 'Corn_(maize)___healthy',
    _norm_key('Grape Black Rot'): 'Grape___Black_rot',
    _norm_key('Grape Black Measles'): 'Grape___Esca_(Black_Measles)',
    _norm_key('Grape Leaf Blight'): 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    _norm_key('Grape Healthy'): 'Grape___healthy',
    _norm_key('Peach Bacterial Spot'): 'Peach___Bacterial_spot',
    _norm_key('Peach Healthy'): 'Peach___healthy',
    _norm_key('Pepper Bell Bacterial Spot'): 'Pepper,_bell___Bacterial_spot',
    _norm_key('Pepper (Bell) Bacterial Spot'): 'Pepper,_bell___Bacterial_spot',
    _norm_key('Pepper Bell Healthy'): 'Pepper,_bell___healthy',
    _norm_key('Soybean Healthy'): 'Soybean___healthy',
    _norm_key('Soyabean Healthy'): 'Soybean___healthy',
    _norm_key('Squash Powdery Mildew'): 'Squash___Powdery_mildew',
    _norm_key('Strawberry Leaf Scorch'): 'Strawberry___Leaf_scorch',
    _norm_key('Strawberry Healthy'): 'Strawberry___healthy',
    _norm_key('Tomato Bacterial Spot'): 'Tomato___Bacterial_spot',
    _norm_key('Tomato Early Blight'): 'Tomato___Early_blight',
    _norm_key('Tomato Late Blight'): 'Tomato___Late_blight',
    _norm_key('Tomato Spider Mites'): 'Tomato___Spider_mites Two-spotted_spider_mite',
    _norm_key('Tomato Leaf Mold'): 'Tomato___Leaf_Mold',
    _norm_key('Tomato Leaf Mould'): 'Tomato___Leaf_Mold',
    _norm_key('Tomato Septoria Leaf Spot'): 'Tomato___Septoria_leaf_spot',
    _norm_key('Tomato Mosaic Virus'): 'Tomato___Tomato_mosaic_virus',
    _norm_key('Tomato Yellow Leaf Curl Virus'): 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    _norm_key('Potato Early Blight'): 'Potato___Early_blight',
    _norm_key('Potato Late Blight'): 'Potato___Late_blight',
    _norm_key('Potato Healthy'): 'Potato___healthy',
    _norm_key('Raspberry Healthy'): 'Raspberry___healthy',
}

def map_friendly_label(label: str) -> str:
    if not label:
        return label
    if label in disease_classes:
        return label
    key = _norm_key(label)
    mapped = _FRIENDLY_TO_CLASS.get(key)
    if mapped:
        return mapped
    # heuristic healthy mapping
    if 'healthy' in key:
        for crop in ['Apple','Blueberry','Cherry_(including_sour)','Corn_(maize)','Grape','Peach','Pepper,_bell','Potato','Raspberry','Soybean','Strawberry','Tomato']:
            if _norm_key(crop).split()[0] in key:
                candidate = f"{crop}___healthy"
                if candidate in disease_classes:
                    return candidate
    return label

# Load the disease classification model if ML deps are available
disease_model = None
if ML_AVAILABLE:
    effnet_path = os.path.join(base_dir, 'models', 'efficientnet_b3_disease_model.pth')
    resnet_model_path = os.path.join(base_dir, 'models', 'plant_disease_model.pth')

    # Try EfficientNet-B3 first if checkpoint exists
    if os.path.exists(effnet_path):
        try:
            from torchvision.models import efficientnet_b3
            print("Loading EfficientNet-B3 disease model (classes:", len(disease_classes), ") ...")
            model = efficientnet_b3(weights=None)
            in_features = model.classifier[1].in_features
            import torch.nn as nn
            model.classifier[1] = nn.Linear(in_features, len(disease_classes))
            # PyTorch 2.6+ defaults torch.load(weights_only=True) which can fail for some checkpoints.
            # Try standard load first; if it fails, retry with weights_only=False for trusted local file.
            try:
                state = torch.load(effnet_path, map_location=torch.device('cpu'))
            except TypeError:
                # Older torch without weights_only support raised TypeError on unexpected kwarg.
                state = torch.load(effnet_path, map_location=torch.device('cpu'))
            except Exception:
                # Retry with weights_only disabled (only safe for trusted local checkpoints)
                state = torch.load(effnet_path, map_location=torch.device('cpu'), weights_only=False)
            model.load_state_dict(state, strict=False)
            model.eval()
            disease_model = model
            print("✅ Loaded EfficientNet-B3 disease model successfully")
        except Exception as e:
            print(f"❌ Failed to load EfficientNet-B3 model: {e}")
            disease_model = None

    # Fallback to ResNet9 if EfficientNet not available
    if disease_model is None and os.path.exists(resnet_model_path):
        try:
            print("Loading ResNet9 disease model...")
            # ResNet9 checkpoint was trained on the default 38 PlantVillage classes.
            # Force label space to DEFAULT_DISEASE_CLASSES to match weights.
            MODEL_CLASSES = list(DEFAULT_DISEASE_CLASSES)
            disease_model = ResNet9(3, len(MODEL_CLASSES))
            disease_model.load_state_dict(torch.load(resnet_model_path, map_location=torch.device('cpu'), weights_only=False))
            disease_model.eval()
            print("✅ Loaded ResNet9 disease model successfully")
        except Exception as e:
            print(f"❌ Failed to load ResNet9 model: {e}")
            disease_model = None

    if disease_model is None:
        print("❌ No disease model could be loaded. Ensure a valid checkpoint exists in app/models")

# Load the crop recommendation model if file exists
crop_recommendation_model = None
crop_recommendation_model_path = os.path.join(base_dir, 'models', 'RandomForest.pkl')
if os.path.exists(crop_recommendation_model_path):
    try:
        crop_recommendation_model = pickle.load(open(crop_recommendation_model_path, 'rb'))
    except Exception:
        crop_recommendation_model = None

# Lightweight rules-based fallback to avoid failures when the sklearn pickled
# model cannot be loaded or used due to version mismatch. This ensures the
# crop recommendation feature keeps working in a degraded but helpful mode.
def simple_crop_recommendation(N, P, K, temperature, humidity, ph, rainfall):
    """Return a simple heuristic crop recommendation when ML model is unavailable.

    The rules below are basic and intended as a graceful fallback so the
    application remains useful even if the pickled sklearn model cannot be
    loaded due to version incompatibilities.
    """
    try:
        # Normalize inputs to safe ranges
        ph = max(3.5, min(9.0, float(ph)))
        rainfall = max(0.0, float(rainfall))
        temperature = float(temperature)
        humidity = float(humidity)
    except Exception:
        # If parsing fails, provide a sensible default
        return "rice"

    # Normalize macronutrients
    N = int(N); P = int(P); K = int(K)

    # More sophisticated rules that consider temperature and humidity differences
    
    # High humidity regions (tropical/subtropical) - PRIORITY 1
    if humidity >= 75:
        if temperature >= 25:
            if rainfall >= 150:
                return "rice"  # Tropical rice
            else:
                return "maize"  # Tropical maize
        else:
            return "rice"  # Cool humid = rice
    
    # Hot and dry regions - PRIORITY 2
    elif temperature >= 30 and humidity < 50:
        if rainfall >= 100:
            return "cotton"  # Hot dry with some rain = cotton
        else:
            return "sorghum"  # Hot dry = drought-tolerant sorghum
    
    # Moderate temperature regions - PRIORITY 3
    elif 20 <= temperature < 30:
        if humidity >= 60:
            if rainfall >= 120:
                return "maize"  # Moderate temp, humid = maize
            else:
                return "wheat"  # Moderate temp, humid, low rain = wheat
        else:
            if rainfall >= 100:
                return "wheat"  # Moderate temp, dry, good rain = wheat
            else:
                return "chickpea"  # Moderate temp, dry, low rain = chickpea
    
    # Cool regions - PRIORITY 4
    elif temperature < 20:
        if humidity >= 60:
            return "wheat"  # Cool humid = wheat
        else:
            if rainfall >= 80:
                return "wheat"  # Cool dry, good rain = wheat
            else:
                return "chickpea"  # Cool dry, low rain = chickpea
    
    # Special cases based on soil conditions - PRIORITY 5
    # Low pH regions
    if ph < 6.0 and N >= 30:
        return "soybean"  # Acidic soil = soybean
    
    # Low macronutrients overall
    if K < 30 and N < 30 and P < 30:
        return "pigeonpeas"  # Poor soil = pigeonpeas
    
    # High K and warm temps
    if K >= 60 and temperature >= 28 and rainfall >= 60:
        return "cotton"  # Rich soil, warm = cotton
    
    # Default fallback
    return "sorghum"

# ===============================================================================================

# Custom functions for fetching Google prediction and weather details

def fetch_google_prediction(query):
    """
    Fetch Google prediction based on a search query.
    :param query: The disease or crop-related search query
    :return: Google's prediction (string)
    """
    google_url = f"https://www.google.com/search?q={query}&ie=UTF-8"
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(google_url, headers=headers)

    # Parse the search results to extract prediction (adjust as needed based on Google search result structure)
    soup = BeautifulSoup(response.text, 'html.parser')
    prediction = soup.find('div', class_='BNeawe iBp4i AP7Wnd')  # Update the class based on actual result
    return prediction.text if prediction else "No prediction found"

# ===============================================================================================

def weather_fetch(city_name: str):
    """Fetch weather for a city using an external API if configured, otherwise use location-based defaults.

    Returns: (temperature_c, humidity_pct, condition_text)
    """
    # Try to get API key from environment or config
    api_key = os.getenv("WEATHER_API_KEY") or getattr(config, 'weather_api_key', None)
    api_url = os.getenv("WEATHER_API_URL", "https://api.weatherapi.com/v1/current.json")

    if api_key:
        try:
            params = {"key": api_key, "q": city_name or "London", "aqi": "no"}
            resp = requests.get(api_url, params=params, timeout=10)
            if resp.ok:
                data = resp.json()
                current = data.get("current", {})
                condition = current.get("condition", {})
                temperature = float(current.get("temp_c", 25))
                humidity = float(current.get("humidity", 60))
                condition_text = str(condition.get("text", "Partly cloudy"))
                print(f"Weather fetched for {city_name}: {temperature}°C, {humidity}% humidity")
                return temperature, humidity, condition_text
            else:
                print(f"Weather API returned status {resp.status_code} for city {city_name}")
        except Exception as e:
            print(f"weather_fetch: API error for city {city_name}: {e}")

    # Location-based defaults instead of neutral defaults
    city_lower = city_name.lower() if city_name else "london"
    
    # Provide more realistic location-based defaults
    location_defaults = {
        "london": (15.0, 75.0, "Cloudy"),
        "mumbai": (30.0, 80.0, "Humid"),
        "delhi": (35.0, 45.0, "Hot"),
        "bangalore": (25.0, 70.0, "Pleasant"),
        "chennai": (32.0, 85.0, "Hot and Humid"),
        "kolkata": (28.0, 80.0, "Humid"),
        "hyderabad": (30.0, 65.0, "Warm"),
        "pune": (28.0, 60.0, "Pleasant"),
        "ahmedabad": (32.0, 50.0, "Hot"),
        "jaipur": (30.0, 40.0, "Dry"),
        "new york": (20.0, 65.0, "Cool"),
        "tokyo": (18.0, 70.0, "Mild"),
        "paris": (15.0, 70.0, "Cool"),
        "sydney": (22.0, 60.0, "Mild"),
        "singapore": (28.0, 85.0, "Hot and Humid")
    }
    
    # Find matching city or use closest match
    for city_key, defaults in location_defaults.items():
        if city_key in city_lower:
            print(f"Using location-based defaults for {city_name}: {defaults[0]}°C, {defaults[1]}% humidity")
            return defaults
    
    # Default fallback with some variation based on city name
    base_temp = 25.0
    base_humidity = 60.0
    
    # Add some variation based on city name hash
    city_hash = hash(city_name) if city_name else 0
    temp_variation = (city_hash % 20) - 10  # -10 to +10 degree variation
    humidity_variation = (city_hash % 30) - 15  # -15 to +15% variation
    
    final_temp = max(5.0, min(45.0, base_temp + temp_variation))
    final_humidity = max(20.0, min(95.0, base_humidity + humidity_variation))
    
    print(f"Using calculated defaults for {city_name}: {final_temp}°C, {final_humidity}% humidity")
    return final_temp, final_humidity, "Partly cloudy"

def predict_image(img, model=disease_model):
    """
    Transform image to tensor and predict disease label.
    :param img: Image file
    :param model: Trained PyTorch model
    :return: Prediction (string)
    """
    if not ML_AVAILABLE or model is None:
        raise RuntimeError("ML components are not available on this server.")

    # Two alternative preprocessing pipelines; pick the one with higher confidence
    # A: ImageNet-style 224 center crop + norm
    norm_imagenet = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    pipeline_a = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        norm_imagenet
    ])
    # B: 256 square resize + 0.5/0.5 norm (closer to many PlantVillage trainings)
    norm_half = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    pipeline_b = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        norm_half
    ])

    try:
        image = Image.open(io.BytesIO(img)).convert('RGB')
        # Generate PIL views first (original + hflip), then apply pipelines
        from torchvision.transforms import functional as F
        pil_views = [image, F.hflip(image)]

        # Build batches for each pipeline
        views_a = [pipeline_a(v) for v in pil_views]
        views_b = [pipeline_b(v) for v in pil_views]
        batch_a = torch.stack(views_a, dim=0)
        batch_b = torch.stack(views_b, dim=0)

        probs_a = conf_a = idx_a = None
        probs_b = conf_b = idx_b = None

        with torch.no_grad():
            # Try 256 pipeline first (often matches training)
            try:
                logits_b = model(batch_b)
                probs_b = torch.softmax(logits_b, dim=1).mean(dim=0)
                conf_b, idx_b = torch.max(probs_b, dim=0)
            except Exception as e:
                print(f"predict_image: 256 pipeline forward failed: {e}")
            # Try 224 pipeline
            try:
                logits_a = model(batch_a)
                probs_a = torch.softmax(logits_a, dim=1).mean(dim=0)
                conf_a, idx_a = torch.max(probs_a, dim=0)
            except Exception as e:
                print(f"predict_image: 224 pipeline forward failed: {e}")

        # Decide which pipeline output to use
        if conf_a is None and conf_b is None:
            raise RuntimeError("Both pipelines failed in model forward")
        if conf_a is None:
            probs_avg, pred_idx, chosen = probs_b, int(idx_b.item()), 'B'
        elif conf_b is None:
            probs_avg, pred_idx, chosen = probs_a, int(idx_a.item()), 'A'
        else:
            if float(conf_b) > float(conf_a):
                probs_avg, pred_idx, chosen = probs_b, int(idx_b.item()), 'B'
            else:
                probs_avg, pred_idx, chosen = probs_a, int(idx_a.item()), 'A'

        # Debug: log top-5 classes to diagnose constant outputs
        try:
            topk = torch.topk(probs_avg, k=min(5, probs_avg.shape[0]))
            top_probs = topk.values.cpu().numpy().tolist()
            top_indices = topk.indices.cpu().numpy().tolist()
            top_labels = [MODEL_CLASSES[i] if 0 <= i < len(MODEL_CLASSES) else str(i) for i in top_indices]
            print(f"disease_predict top5 (pipe {chosen}):", list(zip(top_labels, [round(p, 4) for p in top_probs])))
        except Exception:
            pass

        # Safe mapping to class label
        if 0 <= pred_idx < len(MODEL_CLASSES):
            return MODEL_CLASSES[pred_idx]
        return "Unknown"
        
    except Exception as e:
        print(f"Error in predict_image: {e}")
        raise RuntimeError(f"Could not process image: {e}")

# ===============================================================================================

def gemini_generate(prompt: str):
    api_key = os.getenv("GEMINI_API_KEY") or getattr(config, 'gemini_api_key', None)
    if not api_key:
        return None
    models = [os.getenv("GEMINI_MODEL", "gemini-2.5-flash"), "gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-flash-002", "gemini-1.5-pro"]
    versions = ["v1", "v1beta"]
    payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    for ver in versions:
        for name in models:
            try:
                url = f"https://generativelanguage.googleapis.com/{ver}/models/{name}:generateContent?key={api_key}"
                resp = requests.post(url, json=payload, timeout=15)
                if resp.ok:
                    data = resp.json()
                    cands = data.get("candidates", [])
                    if cands:
                        parts = cands[0].get("content", {}).get("parts", [])
                        if parts and isinstance(parts[0], dict) and "text" in parts[0]:
                            return str(parts[0]["text"]).strip()
                else:
                    try:
                        print(f"Gemini REST {ver}/{name} HTTP {resp.status_code}: {resp.text[:200]}")
                    except Exception:
                        pass
            except Exception:
                pass
    return None

# ------------------------------------ FLASK APP -------------------------------------------------

app = Flask(__name__)
# Allow up to 25MB uploads to accommodate high-res photos and collages
app.config['MAX_CONTENT_LENGTH'] = 25 * 1024 * 1024

# Render home page
@app.route('/')
def home():
    title = 'CropCare 🌾🌾- Home'
    return render_template('index.html', title=title)

# Render crop recommendation form page
@app.route('/crop-recommend')
def crop_recommend():
    title = 'CropCare - Crop Recommendation'
    return render_template('crop.html', title=title)

# Render fertilizer recommendation form page
@app.route('/fertilizer')
def fertilizer_recommendation():
    title = 'CropCare - Fertilizer Suggestion'
    return render_template('fertilizer.html', title=title)

# Render crop recommendation result page
@app.route('/crop-predict', methods=['POST'])
def crop_prediction():
    title = 'CropCare - Crop Recommendation'

    if request.method == 'POST':
        try:
            N = int(request.form.get('nitrogen', 0))
            P = int(request.form.get('phosphorous', 0))
            K = int(request.form.get('pottasium', 0))
            ph = float(request.form.get('ph', 7))
            rainfall = float(request.form.get('rainfall', 0))
        except ValueError:
            return render_template('try_again.html', title=title)

        city_raw = request.form.get("city", "") or ""
        city = city_raw.strip() or "London"

        temperature, humidity, condition = weather_fetch(city)

        # Build feature vector with fetched weather
        data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
        
        if crop_recommendation_model is not None:
            try:
                my_prediction = crop_recommendation_model.predict(data)
                final_prediction = my_prediction[0]
                print(f"crop_prediction: using ML model prediction for {city} - {final_prediction}")
                return render_template('crop-result.html', prediction=final_prediction,
                                       temperature=temperature, humidity=humidity, condition=condition, city=city,
                                       N=N, P=P, K=K, ph=ph, rainfall=rainfall,
                                       source="ml", title=title)
            except Exception as e:
                print(f"crop_prediction: sklearn.predict failed: {e}")
                # Gracefully fall back if sklearn prediction fails at runtime
                final_prediction = simple_crop_recommendation(N, P, K, temperature, humidity, ph, rainfall)
                print(f"crop_prediction: using fallback rules for {city} - {final_prediction}")
                return render_template('crop-result.html', prediction=final_prediction,
                                       temperature=temperature, humidity=humidity, condition=condition, city=city,
                                       N=N, P=P, K=K, ph=ph, rainfall=rainfall,
                                       source="fallback", title=title)
        else:
            # Use fallback rules when model unavailable
            final_prediction = simple_crop_recommendation(N, P, K, temperature, humidity, ph, rainfall)
            print(f"crop_prediction: using fallback rules for {city} - {final_prediction}")
            return render_template('crop-result.html', prediction=final_prediction,
                                   temperature=temperature, humidity=humidity, condition=condition, city=city,
                                   N=N, P=P, K=K, ph=ph, rainfall=rainfall,
                                   source="fallback", title=title)

# Render fertilizer recommendation result page
@app.route('/fertilizer-predict', methods=['POST'])
def fert_recommend():
    title = 'CropCare - Fertilizer Suggestion'
    crop_name = str(request.form.get('cropname', '')).strip()
    N = int(request.form['nitrogen'])
    P = int(request.form['phosphorous'])
    K = int(request.form['pottasium'])

    df = pd.read_csv(os.path.join(base_dir, 'Data', 'fertilizer.csv'))
    # Normalize both sides to lowercase for case-insensitive match
    rows = df[df['Crop'].str.lower() == crop_name.lower()]
    if rows.empty:
        return render_template('try_again.html', title=title)

    nr = rows['N'].iloc[0]
    pr = rows['P'].iloc[0]
    kr = rows['K'].iloc[0]

    n, p, k = nr - N, pr - P, kr - K
    temp = {abs(n): "N", abs(p): "P", abs(k): "K"}
    max_value = temp[max(temp.keys())]

    key = f"{max_value}{'High' if eval(max_value.lower()) < 0 else 'low'}"
    response = Markup(str(fertilizer_dic[key]))

    return render_template('fertilizer-result.html', recommendation=response, title=title)

# Render disease prediction result page
@app.route('/disease-predict', methods=['GET', 'POST'])
def disease_prediction():
    title = 'CropCare - Disease Detection'

    if request.method == 'POST':
        file = request.files.get('file')
        camera_data_url = request.form.get('camera_image')
        # Optional tiling controls for collages
        try:
            rows = max(1, int(request.form.get('rows', '1')))
            cols = max(1, int(request.form.get('cols', '1')))
        except Exception:
            rows, cols = 1, 1
        img_bytes = None

        # Prefer uploaded file if present
        if file and getattr(file, 'filename', ''):
            img_bytes = file.read()
        elif camera_data_url:
            # Support both full data URLs and raw base64 strings
            try:
                match = re.match(r"^data:image/[^;]+;base64,(.+)$", camera_data_url)
                if match:
                    img_bytes = base64.b64decode(match.group(1))
                else:
                    # Try raw base64 payload
                    img_bytes = base64.b64decode(camera_data_url)
            except Exception:
                img_bytes = None

        if img_bytes is None:
            return render_template('disease.html', title=title, error_message="Please upload or capture an image.")

        # Guard against missing model but don't crash the view
        if disease_model is None:
            return render_template('disease.html', title=title, error_message="Disease model is not available on this server.")

        # Predict with the model — handle collage tiling if requested
        try:
            if rows * cols == 1:
                model_prediction = predict_image(img_bytes)
                # If JSON format requested, return minimal JSON
                fmt = (request.form.get('format') or request.args.get('format') or '').lower()
                if fmt == 'json':
                    return jsonify({
                        'rows': 1,
                        'cols': 1,
                        'predictions': [model_prediction]
                    })
            else:
                image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
                w, h = image.size
                tile_w = max(1, w // cols)
                tile_h = max(1, h // rows)
                votes = []
                tile_preds = []
                for r in range(rows):
                    for c in range(cols):
                        left = c * tile_w
                        upper = r * tile_h
                        right = min(w, left + tile_w)
                        lower = min(h, upper + tile_h)
                        tile = image.crop((left, upper, right, lower))
                        buf = io.BytesIO()
                        tile.save(buf, format='PNG')
                        pred = predict_image(buf.getvalue())
                        votes.append(pred)
                        tile_preds.append(pred)
                # If JSON format requested, optionally evaluate vs provided labels
                fmt = (request.form.get('format') or request.args.get('format') or '').lower()
                if fmt == 'json':
                    labels_raw = request.form.get('labels') or request.args.get('labels')
                    metrics = None
                    if labels_raw:
                        try:
                            # Accept JSON array or newline/comma separated
                            if labels_raw.strip().startswith('['):
                                gt = json.loads(labels_raw)
                            else:
                                gt = [x.strip() for x in re.split(r'[\n,]+', labels_raw) if x.strip()]
                            correct = sum(1 for a,b in zip(tile_preds, gt) if a == b)
                            metrics = {
                                'provided': len(gt),
                                'predicted': len(tile_preds),
                                'matched': correct,
                                'accuracy': round(correct / max(1,len(gt)), 4)
                            }
                        except Exception as _e:
                            metrics = {'error': 'Could not parse labels'}
                    return jsonify({
                        'rows': rows,
                        'cols': cols,
                        'predictions': tile_preds,
                        'metrics': metrics
                    })
                # Majority vote
                if votes:
                    model_prediction = max(set(votes), key=votes.count)
                else:
                    model_prediction = predict_image(img_bytes)
        except Exception as e:
            print(f"disease_prediction: model error: {e}")
            return render_template('disease.html', title=title, error_message="Could not analyze the image. Try another image.")

        # Try to enrich with Google, but don't fail the page if scraping fails
        try:
            google_prediction = fetch_google_prediction(model_prediction)
        except Exception as e:
            print(f"disease_prediction: google fetch error: {e}")
            google_prediction = "No prediction found"

        # Weather info — resilient to API/network issues
        city = request.form.get("city", "London")
        try:
            temperature, humidity, condition = weather_fetch(city)
        except Exception as e:
            print(f"disease_prediction: weather fetch error: {e}")
            temperature, humidity, condition = 25.0, 60.0, "Partly cloudy"

        # Extract crop type from disease prediction (e.g., "Apple___Black_rot" -> "Apple")
        detected_crop = model_prediction.split('___')[0] if '___' in model_prediction else model_prediction
        
        # Map prediction and display results (fallback to raw label if missing)
        mapped = disease_dic.get(model_prediction, model_prediction)
        model_prediction = Markup(str(mapped))
        google_prediction = Markup(f"Google's Prediction: {google_prediction}")

        # Render the template with predictions and weather data
        return render_template('disease-result.html', 
                               model_prediction=model_prediction, 
                               google_prediction=google_prediction, 
                               detected_crop=detected_crop,
                               temperature=temperature, 
                               humidity=humidity, 
                               condition=condition, city=city, title=title)

    return render_template('disease.html', title=title)

# AI Search endpoint
@app.route('/ai_search', methods=['POST', 'GET'])
def ai_search():
    """AI-powered search functionality for agricultural queries using Gemini"""
    try:
        data = request.get_json(silent=True) or {}
        query_raw = data.get('query') or request.form.get('query') or request.args.get('query') or ''
        query = str(query_raw).lower().strip()

        if not query:
            return jsonify({'answer': 'Please enter a search query.'})

        # Fallback simple responses for common keywords
        if 'apple' in query and 'scab' in query:
            answer = (
                "🦠 **Apple Scab Disease:**\n"
                "Apple Scab is caused by the fungus *Venturia inaequalis*.\n"
                "Symptoms: dark spots on leaves and fruit.\n"
                "Control: apply fungicides, prune affected branches.\n"
                "Try our Disease Detection tool for more precise diagnosis!"
            )

        elif 'wheat' in query:
            answer = (
                "🌾 **Wheat Information:**\n"
                "Wheat is a cereal grain needing 400–600mm rainfall, 15–25°C temperature,\n"
                "and well-drained soil (pH 6.0–7.5). Ideal for temperate climates."
            )

        elif 'fertilizer' in query or 'nutrient' in query:
            answer = (
                "🌱 **Fertilizer Information:**\n"
                "Use our Fertilizer Recommendation tool for personalized NPK ratios.\n"
                "It analyzes soil pH, moisture, and weather conditions for accuracy."
            )

        else:
            prompt = (
                f"You are an agricultural expert AI assistant. "
                f"Answer this query concisely and accurately:\n\nUser Query: {query}\n\n"
                "Include scientific details and practical advice if relevant."
            )

            generated = gemini_generate(prompt)
            if not generated and gemini_model is not None:
                try:
                    response = gemini_model.generate_content(prompt)
                    generated = response.text.strip() if response and getattr(response, 'text', None) else None
                except Exception as e:
                    print(f"Gemini error: {e}")
                    generated = None
            if generated:
                answer = generated
            else:
                answer = (
                    "🤖 AI temporarily unavailable. Please try again later or ask about specific crops, "
                    "diseases, or fertilizers."
                )

        return jsonify({'answer': answer})

    except Exception as e:
        print(f"AI search error: {e}")
        return jsonify({
            'answer': 'Sorry, I encountered an error. Please try again or use our specialized tools.'
        })
# ===============================================================================================

if __name__ == '__main__':
    port = int(os.getenv('PORT', '5001'))
    host = os.getenv('HOST', '0.0.0.0')
    app.run(host=host, port=port, debug=True)
    