# 🌿 LeafSense Pro — Plant Disease Detection Platform

AI-powered plant pathology platform built with Flask + MobileNetV2.

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```
Open http://localhost:5000

## Train the AI Model

1. Download PlantVillage dataset from Kaggle
2. Organise as `dataset/train/`, `dataset/val/`, `dataset/test/`
3. Run: `python train_model.py --data dataset/ --epochs 15`

## Features
- AI diagnosis (38 disease classes, 14 crops)
- Internet Identity + email auth
- SQLite prediction history
- Research analytics dashboard
- Field tips library
