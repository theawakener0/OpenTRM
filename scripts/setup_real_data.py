import os
import json
import urllib.request
from pathlib import Path

def setup_real_data():
    """
    Downloads a few real images and creates a dataset.json file 
    to demonstrate training on real data.
    """
    # 1. Create directories
    base_dir = Path("data")
    img_dir = base_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Created directory: {img_dir}")

    # 2. Define some real samples (Image URL, Filename, Caption)
    samples = [
        (
            "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/640px-Cat03.jpg",
            "cat.jpg",
            "A close up of a cat looking at the camera."
        ),
        (
            "https://upload.wikimedia.org/wikipedia/commons/thumb/4/4d/Cat_March_2010-1.jpg/640px-Cat_March_2010-1.jpg",
            "cat_standing.jpg",
            "A cat standing on a wooden deck."
        ),
        (
            "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a3/June_odd-eyed-cat.jpg/640px-June_odd-eyed-cat.jpg",
            "white_cat.jpg",
            "A white cat with heterochromia eyes sitting on a surface."
        ),
        (
            "https://upload.wikimedia.org/wikipedia/commons/thumb/9/9e/Lion_%28Panthera_leo%29_male_6y.jpg/640px-Lion_%28Panthera_leo%29_male_6y.jpg",
            "lion.jpg",
            "A male lion lying on the ground."
        ),
        (
            "https://upload.wikimedia.org/wikipedia/commons/thumb/6/68/Orange_tabby_cat_sitting_on_fallen_leaves-Hisashi-01A.jpg/640px-Orange_tabby_cat_sitting_on_fallen_leaves-Hisashi-01A.jpg",
            "tabby_cat.jpg",
            "An orange tabby cat sitting on fallen leaves."
        )
    ]

    dataset = []
    
    print("Downloading images...")
    for url, filename, caption in samples:
        filepath = img_dir / filename
        try:
            if not filepath.exists():
                print(f"Downloading {filename}...")
                # Add user agent to avoid 403
                opener = urllib.request.build_opener()
                opener.addheaders = [('User-agent', 'Mozilla/5.0')]
                urllib.request.install_opener(opener)
                urllib.request.urlretrieve(url, filepath)
            else:
                print(f"Skipping {filename} (already exists)")
            
            # Add to dataset multiple times with variations to simulate a larger dataset
            # In a real scenario, you'd have unique images
            dataset.append({
                "image_path": str(filepath),
                "text": f"Describe this image. {caption}"
            })
            dataset.append({
                "image_path": str(filepath),
                "text": f"What is in this picture? {caption}"
            })
            
        except Exception as e:
            print(f"Failed to download {url}: {e}")

    # 3. Save dataset.json
    json_path = base_dir / "dataset.json"
    with open(json_path, "w") as f:
        json.dump(dataset, f, indent=2)
    
    print(f"\nCreated real dataset with {len(dataset)} samples at {json_path}")
    print("You can now run training with: python training/train.py --real")

if __name__ == "__main__":
    setup_real_data()
