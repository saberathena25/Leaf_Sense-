"""
Download complete PlantVillage dataset from Kaggle.
Requires Kaggle API token (kaggle.json) in ~/.kaggle/ folder.
"""
import os
import subprocess
import sys

def install_kaggle():
    """Install Kaggle API if not already installed."""
    try:
        import kaggle
        print("✓ Kaggle API already installed")
        return True
    except ImportError:
        print("Installing Kaggle API...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])
        print("✓ Kaggle API installed")
        return True

def check_kaggle_credentials():
    """Check if Kaggle credentials are configured."""
    home = os.path.expanduser("~")
    kaggle_dir = os.path.join(home, ".kaggle")
    kaggle_json = os.path.join(kaggle_dir, "kaggle.json")
    
    if os.path.exists(kaggle_json):
        print(f"✓ Kaggle credentials found at {kaggle_json}")
        # Set permissions on Windows
        try:
            os.chmod(kaggle_json, 0o600)
        except:
            pass
        return True
    else:
        print("❌ Kaggle credentials not found!")
        print("\n📋 Setup Instructions:")
        print("1. Go to https://www.kaggle.com/account")
        print("2. Click 'Create New API Token'")
        print("3. Download kaggle.json file")
        print(f"4. Place it in: {kaggle_dir}\\kaggle.json")
        print("5. Run this script again")
        return False

def download_dataset(output_dir):
    """Download PlantVillage dataset from Kaggle."""
    print("\n📥 Downloading PlantVillage dataset...")
    print("This may take 10-30 minutes depending on your internet speed...")
    print("Dataset size: ~750MB compressed")
    
    try:
        # Use kaggle CLI to download
        subprocess.check_call([
            sys.executable, "-m", "kaggle", "datasets", "download",
            "emmarex/plantdisease",
            "-p", output_dir,
            "--unzip"
        ])
        print("\n✓ Dataset downloaded and extracted successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Download failed: {e}")
        print("\nAlternative manual download:")
        print("1. Go to: https://www.kaggle.com/datasets/emmarex/plantdisease")
        print("2. Click 'Download' button")
        print("3. Extract to: " + output_dir)
        return False

def main():
    print("=" * 60)
    print("PlantVillage Dataset Downloader")
    print("=" * 60)
    
    # Check installation
    if not install_kaggle():
        print("Failed to install Kaggle API")
        return
    
    # Check credentials
    if not check_kaggle_credentials():
        return
    
    # Define output directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, "plantvillage_complete")
    os.makedirs(output_dir, exist_ok=True)
    
    # Download
    if download_dataset(output_dir):
        print("\n✅ Download complete!")
        print(f"Dataset location: {output_dir}")
        print("\nNext step: Run train_model.py --data plantvillage_complete")
    else:
        print("\n⚠️ Download incomplete. Please download manually.")

if __name__ == "__main__":
    main()
