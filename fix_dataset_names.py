"""
Fix dataset folder names to match app's DISEASE_INFO keys exactly.
This ensures trained model predictions will match disease information.
"""
import os
import shutil

# Mapping from old names to new names (must match DISEASE_INFO keys in app.py)
FOLDER_RENAMES = {
    # Tomato classes
    "Tomato_Bacterial_spot": "Tomato___Bacterial_spot",
    "Tomato_Early_blight": "Tomato___Early_blight",
    "Tomato_Late_blight": "Tomato___Late_blight",
    "Tomato_Leaf_Mold": "Tomato___Leaf_Mold",
    "Tomato_Septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato___Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot": "Tomato___Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato__Tomato_mosaic_virus": "Tomato___Tomato_mosaic_virus",
    "Tomato_healthy": "Tomato___healthy",
    
    # Potato classes
    "Potato___Early_blight": "Potato___Early_blight",  # Already correct
    "Potato___Late_blight": "Potato___Late_blight",    # Already correct
    "Potato___healthy": "Potato___healthy",            # Already correct
    
    # Pepper classes
    "Pepper__bell___Bacterial_spot": "Pepper,_bell___Bacterial_spot",
    "Pepper__bell___healthy": "Pepper,_bell___healthy",
}

def fix_folder_names(source_dir):
    """Rename folders in train/val/test splits."""
    
    for split in ['train', 'val', 'test']:
        split_path = os.path.join(source_dir, split)
        if not os.path.exists(split_path):
            print(f"⚠️  Skipping {split} - doesn't exist")
            continue
            
        print(f"\n📁 Processing {split}/ directory...")
        
        for old_name, new_name in FOLDER_RENAMES.items():
            old_path = os.path.join(split_path, old_name)
            new_path = os.path.join(split_path, new_name)
            
            if os.path.exists(old_path):
                if os.path.exists(new_path):
                    print(f"  ⚠️  {new_name} already exists, removing old folder")
                    shutil.rmtree(old_path)
                else:
                    os.rename(old_path, new_path)
                    print(f"  ✓ Renamed: {old_name} → {new_name}")
            elif os.path.exists(new_path):
                print(f"  ✓ Already renamed: {new_name}")
    
    print("\n✅ Folder names updated successfully!")
    print("   Now run: python train_model.py --data dataset --epochs 15 --batch 32")

if __name__ == "__main__":
    dataset_path = r"C:\Users\Suryakant D M\OneDrive\Desktop\PDPS\leafsense_pro\leafsense\dataset"
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found at: {dataset_path}")
        print("   Please run split_dataset.py first to create the dataset splits.")
        exit(1)
    
    print("╔═══════════════════════════════════════════════════════════╗")
    print("║  LeafSense Pro — Fix Dataset Folder Names                 ║")
    print("╚═══════════════════════════════════════════════════════════╝")
    print(f"\nDataset: {dataset_path}")
    print("\nThis will rename folders to match app.py DISEASE_INFO keys:")
    print("  Example: Tomato_Bacterial_spot → Tomato___Bacterial_spot\n")
    
    fix_folder_names(dataset_path)
