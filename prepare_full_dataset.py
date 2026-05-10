"""
Prepare complete PlantVillage dataset for training.
This script organizes the downloaded dataset into proper train/val/test structure.
"""
import os
import shutil
from pathlib import Path

def prepare_dataset(source_dir, output_dir):
    """
    Prepare PlantVillage dataset with all crops.
    Source: Downloaded PlantVillage folder structure
    Output: Organized train/val/test splits
    """
    
    print("=" * 60)
    print("PlantVillage Dataset Preparation")
    print("=" * 60)
    
    # Check if source exists
    if not os.path.exists(source_dir):
        print(f"❌ Source directory not found: {source_dir}")
        print("\n📋 Manual Download Instructions:")
        print("1. Go to: https://www.kaggle.com/datasets/emmarex/plantdisease")
        print("2. Login/Create Kaggle account (free)")
        print("3. Click 'Download' button (~750MB)")
        print("4. Extract the ZIP file")
        print(f"5. Place extracted folder at: {source_dir}")
        return False
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)
    
    # Find all class folders
    class_folders = []
    for item in os.listdir(source_dir):
        item_path = os.path.join(source_dir, item)
        if os.path.isdir(item_path) and not item.startswith('.'):
            class_folders.append(item)
    
    print(f"\n✓ Found {len(class_folders)} disease classes")
    
    # Map folder names to proper class names
    name_mapping = {
        # Original folder names → Proper class names
        "Apple___Apple_scab": "Apple___Apple_scab",
        "Apple___Black_rot": "Apple___Black_rot",
        "Apple___Cedar_apple_rust": "Apple___Cedar_apple_rust",
        "Apple___healthy": "Apple___healthy",
        "Blueberry___healthy": "Blueberry___healthy",
        "Cherry_(including_sour)___Powdery_mildew": "Cherry_(including_sour)___Powdery_mildew",
        "Cherry_(including_sour)___healthy": "Cherry_(including_sour)___healthy",
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot",
        "Corn_(maize)___Common_rust_": "Corn_(maize)___Common_rust_",
        "Corn_(maize)___Northern_Leaf_Blight": "Corn_(maize)___Northern_Leaf_Blight",
        "Corn_(maize)___healthy": "Corn_(maize)___healthy",
        "Grape___Black_rot": "Grape___Black_rot",
        "Grape___Esca_(Black_Measles)": "Grape___Esca_Black_Measles",
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Grape___Leaf_blight_Isariopsis_Leaf_Spot",
        "Grape___healthy": "Grape___healthy",
        "Orange___Haunglongbing_(Citrus_greening)": "Orange___Haunglongbing_Citrus_greening",
        "Peach___Bacterial_spot": "Peach___Bacterial_spot",
        "Peach___healthy": "Peach___healthy",
        "Pepper,_bell___Bacterial_spot": "Pepper__bell___Bacterial_spot",
        "Pepper,_bell___healthy": "Pepper__bell___healthy",
        "Potato___Early_blight": "Potato___Early_blight",
        "Potato___Late_blight": "Potato___Late_blight",
        "Potato___healthy": "Potato___healthy",
        "Raspberry___healthy": "Raspberry___healthy",
        "Soybean___healthy": "Soybean___healthy",
        "Squash___Powdery_mildew": "Squash___Powdery_mildew",
        "Strawberry___Leaf_scorch": "Strawberry___Leaf_scorch",
        "Strawberry___healthy": "Strawberry___healthy",
        "Tomato___Bacterial_spot": "Tomato___Bacterial_spot",
        "Tomato___Early_blight": "Tomato___Early_blight",
        "Tomato___Late_blight": "Tomato___Late_blight",
        "Tomato___Leaf_Mold": "Tomato___Leaf_Mold",
        "Tomato___Septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
        "Tomato___Spider_mites_Two_spotted_spider_mite": "Tomato___Spider_mites_Two_spotted_spider_mite",
        "Tomato___Target_Spot": "Tomato___Target_Spot",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Tomato___Tomato_mosaic_virus": "Tomato___Tomato_mosaic_virus",
        "Tomato___healthy": "Tomato___healthy",
    }
    
    total_images = 0
    valid_classes = []
    
    for class_name in class_folders:
        source_path = os.path.join(source_dir, class_name)
        
        # Get proper class name
        proper_name = name_mapping.get(class_name, class_name)
        
        # Count images
        img_count = len([f for f in os.listdir(source_path) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        
        if img_count == 0:
            continue
            
        total_images += img_count
        valid_classes.append((class_name, proper_name, img_count))
        
        print(f"  • {proper_name}: {img_count} images")
    
    print(f"\n📊 Total: {total_images:,} images across {len(valid_classes)} classes")
    
    # Split each class into train/val/test
    import random
    random.seed(42)
    
    split_ratios = {'train': 0.7, 'val': 0.15, 'test': 0.15}
    
    for class_name, proper_name, img_count in valid_classes:
        source_path = os.path.join(source_dir, class_name)
        images = [f for f in os.listdir(source_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(images)
        
        # Calculate split sizes
        n_train = int(len(images) * split_ratios['train'])
        n_val = int(len(images) * split_ratios['val'])
        
        splits = {
            'train': images[:n_train],
            'val': images[n_train:n_train + n_val],
            'test': images[n_train + n_val:]
        }
        
        # Copy to output directories
        for split_name, img_files in splits.items():
            dest_class_dir = os.path.join(output_dir, split_name, proper_name)
            os.makedirs(dest_class_dir, exist_ok=True)
            
            for img_file in img_files:
                src = os.path.join(source_path, img_file)
                dst = os.path.join(dest_class_dir, img_file)
                shutil.copy2(src, dst)
    
    print(f"\n✅ Dataset preparation complete!")
    print(f"📁 Location: {output_dir}")
    
    # Print statistics
    print("\n📈 Dataset Statistics:")
    for split in ['train', 'val', 'test']:
        split_path = os.path.join(output_dir, split)
        total = sum(len(os.listdir(os.path.join(split_path, c))) 
                   for c in os.listdir(split_path) 
                   if os.path.isdir(os.path.join(split_path, c)))
        print(f"  {split.title()}: {total:,} images")
    
    return True

if __name__ == "__main__":
    import sys
    
    # Default paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Try multiple possible locations
    possible_sources = [
        os.path.join(script_dir, "plantvillage_complete"),
        r"C:\Users\Suryakant D M\OneDrive\Desktop\Minor_6th\PLANT_DISEASE_PREDICTION\PlantVillage",
        r"C:\Users\Suryakant D M\Downloads\plantvillage",
    ]
    
    source_dir = None
    for src in possible_sources:
        if os.path.exists(src):
            source_dir = src
            break
    
    if source_dir is None:
        print("❌ No dataset found! Please download first:")
        print("1. Go to: https://www.kaggle.com/datasets/emmarex/plantdisease")
        print("2. Download and extract")
        print("3. Run this script with the path:")
        print(f"   python prepare_full_dataset.py <path_to_extracted_folder>")
        sys.exit(1)
    
    output_dir = os.path.join(script_dir, "dataset_full")
    
    success = prepare_dataset(source_dir, output_dir)
    
    if success:
        print("\n🚀 Next step: Run training with:")
        print(f"   python train_model.py --data dataset_full --epochs 15 --batch 32")
    else:
        sys.exit(1)
