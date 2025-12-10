import argparse
import os
import json
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset
from PIL import Image

# Configuration for datasets
DATASET_CONFIGS = {
    "vqav2": {
        "hf_id": "HuggingFaceM4/VQAv2",
        "split": "train",
        "image_col": "image",
        "question_col": "question",
        "answer_col": "multiple_choice_answer", 
        "prompt_template": "Question: {question} Answer: {answer}"
    },
    "gqa": {
        "hf_id": "lmms-lab/GQA", 
        "config_name": "train_balanced_images", # Added config name
        "split": "train", 
        "image_col": "image",
        "question_col": "question",
        "answer_col": "answer", 
        "prompt_template": "Question: {question} Answer: {answer}"
    },
    "okvqa": {
        "hf_id": "HuggingFaceM4/OK-VQA", 
        "split": "train",
        "image_col": "image",
        "question_col": "question",
        "answer_col": "answers", 
        "prompt_template": "Question: {question} Answer: {answer}"
    },
    "aokvqa": {
        "hf_id": "HuggingFaceM4/A-OKVQA", 
        "split": "train",
        "image_col": "image",
        "question_col": "question",
        "answer_col": "rationales", # A-OKVQA has rationales and choices, let's use rationales or direct_answers
        "prompt_template": "Question: {question} Answer: {answer}"
    },
    "vizwiz": {
        "hf_id": "lmms-lab/VizWiz-VQA",
        "split": "val", # 'train' split seems unavailable in this repo config, using 'val' for demo
        "image_col": "image",
        "question_col": "question",
        "answer_col": "answers",
        "prompt_template": "Question: {question} Answer: {answer}"
    },
    "docvqa": {
        "hf_id": "HuggingFaceM4/DocVQA",
        "split": "train",
        "image_col": "image",
        "question_col": "question",
        "answer_col": "answers",
        "prompt_template": "Document Question: {question} Answer: {answer}"
    },
    "clevr": {
        "hf_id": "HuggingFaceM4/CLEVR",
        "split": "train",
        "image_col": "image",
        "question_col": "question",
        "answer_col": "answer",
        "prompt_template": "Logic Question: {question} Answer: {answer}"
    },
    "alpaca": {
        "hf_id": "tatsu-lab/alpaca",
        "split": "train",
        "image_col": None, # Text-only
        "question_col": "instruction", # + input
        "answer_col": "output",
        "prompt_template": "Instruction: {question} Response: {answer}"
    },
    "science_qa": {
        "hf_id": "derek-thomas/ScienceQA",
        "split": "train",
        "image_col": "image",
        "question_col": "question",
        "answer_col": "answer", # Need to map index to choice
        "prompt_template": "Science Question: {question} Answer: {answer}"
    }
}

def save_image(image, path):
    if image is None:
        # Create black image for text-only
        image = Image.new('RGB', (224, 224), color='black')
    
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(path)

def process_dataset(name, config, output_dir, num_samples=None):
    print(f"Processing {name} from {config['hf_id']}...")
    
    # Create dataset-specific image directory
    img_dir = output_dir / "images" / name
    img_dir.mkdir(parents=True, exist_ok=True)
    
    # JSONL output file
    jsonl_path = output_dir / "combined_dataset.jsonl"
    
    try:
        # Load dataset (streaming to avoid massive downloads for samples)
        # Handle config_name if present
        if 'config_name' in config:
            ds = load_dataset(config['hf_id'], config['config_name'], split=config['split'], streaming=True, trust_remote_code=True)
        else:
            ds = load_dataset(config['hf_id'], split=config['split'], streaming=True, trust_remote_code=True)
    except Exception as e:
        print(f"Error loading {name}: {e}")
        return 0 # Return 0 on error

    count = 0
    saved_count = 0
    
    # Open JSONL file in append mode
    with open(jsonl_path, "a", encoding="utf-8") as f:
        for item in tqdm(ds):
            if num_samples and count >= num_samples:
                break
                
            try:
                # Extract Image
                if config['image_col'] is None:
                    image = None
                elif config['image_col'] not in item:
                    # Skip if no image column (some rows might be missing it?)
                    if name == 'science_qa' and item.get('image') is None:
                         # ScienceQA has some text-only questions
                         image = None
                    else:
                        continue
                else:
                    image = item[config['image_col']]
                
                # Generate filename
                # Use count to be safe and unique across datasets if we prefix
                img_filename = f"{name}_{count}.jpg"
                img_path = img_dir / img_filename
                
                # Check if image exists (Resume logic)
                if not img_path.exists():
                    save_image(image, img_path)
                
                # Extract Text
                question = item[config['question_col']]
                if name == 'alpaca' and item.get('input'):
                    question += f" Input: {item['input']}"
                
                # Handle Answers
                answer_raw = item[config['answer_col']]
                
                if name == 'science_qa':
                    # ScienceQA answer is index, choices is list
                    choices = item['choices']
                    try:
                        answer = choices[int(answer_raw)]
                    except:
                        answer = str(answer_raw)
                elif isinstance(answer_raw, list):
                    if len(answer_raw) > 0:
                        if isinstance(answer_raw[0], dict) and 'answer' in answer_raw[0]:
                             answer = answer_raw[0]['answer'] 
                        elif name == 'aokvqa':
                             answer = answer_raw[0]
                        else:
                            answer = answer_raw[0]
                    else:
                        continue 
                else:
                    answer = answer_raw
                    
                text = config['prompt_template'].format(question=question, answer=answer)
                
                # Create entry
                entry = {
                    "image_path": str(img_path),
                    "text": text,
                    "source": name,
                    "id": f"{name}_{img_id}"
                }
                
                # Write to JSONL immediately
                f.write(json.dumps(entry) + "\n")
                f.flush() # Ensure it's written
                
                saved_count += 1
                count += 1
                
            except Exception as e:
                print(f"Skipping item due to error: {e}")
                continue
            
    return saved_count

def main():
    parser = argparse.ArgumentParser(description="Download and format VQA datasets for OpenTRM")
    parser.add_argument("--output_dir", type=str, default="data", help="Output directory")
    parser.add_argument("--samples", type=int, default=100, help="Number of samples per dataset (0 for all)")
    parser.add_argument("--datasets", type=str, default="all", help="Comma-separated list of datasets to process")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    target_datasets = args.datasets.split(",")
    if "all" in target_datasets:
        target_datasets = DATASET_CONFIGS.keys()
        
    total_saved = 0
    for name in target_datasets:
        if name in DATASET_CONFIGS:
            count = process_dataset(name, DATASET_CONFIGS[name], output_dir, args.samples if args.samples > 0 else None)
            total_saved += count
            print(f"Added {count} samples from {name}")
        else:
            print(f"Warning: Dataset {name} not found in configuration.")

    print(f"\nTotal samples processed: {total_saved}")
    print(f"Dataset saved to {output_dir / 'combined_dataset.jsonl'}")
    print("To train, run: python training/train.py --real --dataset_path data/combined_dataset.jsonl")

if __name__ == "__main__":
    main()
