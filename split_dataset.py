"""
Split PlantVillage dataset into train/val/test sets
"""
import os
import shutil
import random
from pathlib import Path

def split_dataset(source_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """Split dataset into train, validation, and test sets."""
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)
    
    # Get all class folders
    class_folders = [f for f in os.listdir(source_dir) 
                     if os.path.isdir(os.path.join(source_dir, f))]
    
    print(f"Found {len(class_folders)} classes:")
    for cls in class_folders[:5]:
        print(f"  - {cls}")
    if len(class_folders) > 5:
        print(f"  ... and {len(class_folders) - 5} more")
    
    total_images = 0
    
    for class_name in class_folders:
        class_source = os.path.join(source_dir, class_name)
        
        # Get all image files
        images = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            images.extend(Path(class_source).glob(ext))
        
        images = list(set(images))  # Remove duplicates
        random.shuffle(images)
        
        total_images += len(images)
        
        # Calculate split sizes
        n_train = int(len(images) * train_ratio)
        n_val = int(len(images) * val_ratio)
        n_test = len(images) - n_train - n_val
        
        # Create class folders in each split
        for split in ['train', 'val', 'test']:
            os.makedirs(os.path.join(output_dir, split, class_name), exist_ok=True)
        
        # Copy images to respective folders
        for i, img_path in enumerate(images):
            if i < n_train:
                split = 'train'
            elif i < n_train + n_val:
                split = 'val'
            else:
                split = 'test'
            
            dest = os.path.join(output_dir, split, class_name, img_path.name)
            shutil.copy2(img_path, dest)
        
        print(f"✓ {class_name}: {n_train} train, {n_val} val, {n_test} test")
    
    print(f"\n✅ Total: {total_images} images split successfully!")
    print(f"   Output directory: {output_dir}")

if __name__ == "__main__":
    source = r"C:\Users\Suryakant D M\OneDrive\Desktop\Minor_6th\PLANT_DISEASE_PREDICTION\PlantVillage\PlantVillage"
    output = r"C:\Users\Suryakant D M\OneDrive\Desktop\PDPS\leafsense_pro\leafsense\dataset"
    
    if not os.path.exists(source):
        print(f"Source directory not found: {source}")
        exit(1)
    
    print("Starting dataset split...")
    split_dataset(source, output)
    print("\nDataset is ready for training!")
