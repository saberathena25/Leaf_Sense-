#  LeafSense Pro — Plant Disease Detection Platform

LeafSense Pro is a web-based plant disease detection app that uses a TensorFlow deep learning model to identify diseases across **38 plant-disease classes** from the PlantVillage dataset. Just upload a photo of a leaf and get an instant diagnosis — complete with treatment advice, prevention tips, and economic impact estimates.

Whether you're a farmer trying to catch a blight early or a developer exploring AI in agriculture, this project has something for you.

---

##  What It Actually Does

- **Snap & diagnose** — Upload a JPG, PNG, or WEBP image of a plant leaf and get a prediction in seconds
- **38-class coverage** — Supports 14 plant species including Tomato, Potato, Corn, Grape, Apple, Strawberry, Peach, and more
- **Rich disease knowledge base** — Each prediction comes with pathogen info, severity rating, spread risk, symptoms, treatment protocols, and estimated economic loss
- **Smart fallback** — No TensorFlow model loaded? No problem. A heuristic color-analysis engine kicks in so the app always returns a useful result
- **User accounts & history** — Register, log in, and browse your full scan history with pagination
- **REST API** — Headless JSON endpoints for predictions, stats, and model status
- **Live model status** — `/api/model-status` tells you exactly what's loaded and what mode you're running in

---

##  Supported Plants & Diseases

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

