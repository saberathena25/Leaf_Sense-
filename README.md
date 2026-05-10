# 🌿 LeafSense Pro — Plant Disease Detection Platform

LeafSense Pro is a web-based plant disease detection app that uses a TensorFlow deep learning model to identify diseases across **38 plant-disease classes** from the PlantVillage dataset. Just upload a photo of a leaf and get an instant diagnosis — complete with treatment advice, prevention tips, and economic impact estimates.

Whether you're a farmer trying to catch a blight early or a developer exploring AI in agriculture, this project has something for you.

---

## ✨ What It Does

- **Snap & diagnose** — Upload a JPG, PNG, or WEBP image of a plant leaf and get a prediction in seconds
- **38-class coverage** — Supports 14 plant species including Tomato, Potato, Corn, Grape, Apple, Strawberry, Peach, and more
- **Rich disease knowledge base** — Each prediction comes with pathogen info, severity rating, spread risk, symptoms, treatment protocols, and estimated economic loss
- **Smart fallback** — No TensorFlow model loaded? No problem. A heuristic color-analysis engine kicks in so the app always returns a useful result
- **User accounts & history** — Register, log in, and browse your full scan history with pagination
- **REST API** — Headless JSON endpoints for predictions, stats, and model status
- **Live model status** — `/api/model-status` tells you exactly what's loaded and what mode you're running in

---

## 🌱 Supported Plants & Diseases

| Plant | Conditions Covered |
|---|---|
| Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, TYLCV, Mosaic Virus, Healthy |
| Potato | Early Blight, Late Blight, Healthy |
| Corn / Maize | Gray Leaf Spot, Common Rust, Northern Leaf Blight, Healthy |
| Grape | Black Rot, Esca (Black Measles), Leaf Blight, Healthy |
| Apple | Apple Scab, Black Rot, Cedar Apple Rust, Healthy |
| Peach | Bacterial Spot, Healthy |
| Strawberry | Leaf Scorch, Healthy |
| Blueberry | Healthy |
| Raspberry | Healthy |
| Soybean | Healthy |
| + more | ... |

> Full 38-class PlantVillage taxonomy is supported out of the box.

---

## 🛠 Tech Stack

- **Backend** — Python 3, Flask, SQLAlchemy (SQLite)
- **AI / ML** — TensorFlow / Keras (MobileNetV2-compatible), NumPy, Pillow
- **Database** — SQLite via Flask-SQLAlchemy
- **Auth** — Session-based login with HMAC-hashed passwords
- **Frontend** — Jinja2 templates (bring your own HTML templates)

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/your-username/leafsense-pro.git
cd leafsense-pro
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install flask flask-sqlalchemy werkzeug pillow numpy tensorflow
```

> TensorFlow is optional — the app runs in demo/heuristic mode without it.

### 4. Set up your environment

```bash
export SECRET_KEY="your-secret-key-here"   # Windows: set SECRET_KEY=...
```

### 5. Add your model (optional but recommended)

Place your trained Keras model at:

```
models/plant_model.h5
models/class_names.json   # List of 38 class names in model output order
```

If these files are absent, the app falls back to image-based heuristic analysis automatically.

### 6. Run it

```bash
python app.py
```

Visit `http://127.0.0.1:5000` — you're good to go.

---

## 📁 Project Structure

```
leafsense-pro/
├── app.py                  # Main Flask application
├── database.py             # SQLAlchemy models (User, Prediction)
├── models/
│   ├── plant_model.h5      # Your trained TensorFlow model (not included)
│   └── class_names.json    # Class label mapping
├── uploads/                # Uploaded leaf images (auto-created)
└── templates/
    ├── index.html
    ├── history.html
    ├── prediction_detail.html
    └── error.html
```

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/predict` | Upload an image, get a prediction |
| `GET` | `/api/stats` | Aggregate prediction statistics |
| `GET` | `/api/model-status` | Check TF/PIL/NumPy availability and model mode |
| `GET` | `/prediction/<id>` | View a specific prediction detail page |
| `GET` | `/history` | Authenticated scan history (paginated) |
| `GET` | `/uploads/<filename>` | Serve uploaded leaf images |

### Example: Predict via curl

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -F "image=@your_leaf_photo.jpg"
```

**Response:**
```json
{
  "ok": true,
  "display_name": "Tomato Late Blight",
  "confidence": 0.94,
  "is_healthy": false,
  "pathogen": "Phytophthora infestans",
  "severity": "High",
  "spread": "Very High",
  "symptoms": "Dark brown, greasy water-soaked lesions...",
  "treatment": "Apply copper-based fungicides...",
  "prevention": "Use certified disease-free seeds...",
  "economic_loss": "20–100% yield loss in severe epidemics",
  "mode": "live"
}
```

---

## ⚙️ Configuration

All key settings live in `app.py` under the Flask config block. The most important ones:

| Config Key | Default | Description |
|---|---|---|
| `SECRET_KEY` | `leafsense-dev-secret-change-in-prod` | **Change this in production!** |
| `MAX_CONTENT_LENGTH` | 16 MB | Max upload size |
| `ALLOWED_EXTENSIONS` | png, jpg, jpeg, webp | Accepted image types |
| `MODEL_PATH` | `models/plant_model.h5` | Path to Keras model |
| `CLASS_NAMES_PATH` | `models/class_names.json` | Path to class label JSON |

---

## 🧠 How the Prediction Works

1. **Image upload** — The image is validated, renamed with a UUID, and saved to the uploads folder
2. **Preprocessing** — PIL resizes the image to 224×224 and converts it to a float32 NumPy array compatible with MobileNetV2
3. **Inference** — The TF model runs a forward pass and returns class probabilities
4. **Fallback** — If TensorFlow isn't available or the model file is missing, a color-statistics heuristic (green ratio, brown/yellow presence, texture variance) produces a plausible demo result
5. **Knowledge lookup** — The predicted class name is matched against the built-in 38-class disease database
6. **Persistence** — The result is saved to SQLite and returned as JSON

---

## 🔐 Authentication

The app uses Flask sessions with HMAC-SHA256 password hashing. It's intentionally lightweight for a portfolio/demo project. For production use, consider switching to `bcrypt` or `argon2` and adding CSRF protection.

---

## 📸 Running Without a Trained Model

The app is fully functional without `plant_model.h5`. In demo mode:

- Predictions are generated via heuristic color analysis of the uploaded image
- The API response includes `"mode": "demo"` so you know what you're getting
- All routes, authentication, history, and the knowledge base work normally

This makes it easy to demo the UI and API flow before you have a trained model ready.

---

## 🤝 Contributing

Pull requests are welcome! If you'd like to improve the heuristic fallback, add new disease classes, or extend the frontend, feel free to open an issue first so we can discuss the direction.

---

## 📄 License

MIT — do what you want, just don't blame me if your tomatoes still get blight.

---

## 🙏 Acknowledgements

- [PlantVillage Dataset](https://github.com/spMohanty/PlantVillage-Dataset) — the foundation for the 38-class taxonomy
- TensorFlow / Keras team for MobileNetV2
- Flask and the broader Python web community
