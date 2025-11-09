#!/usr/bin/env python3
"""
split_cyclegan_dataset.py

Splits a paired CycleGAN dataset (containing setA and setB) into train, validation,
and test sets, while maintaining the pairing between the two sets.

This script is the final step to prepare your data for the pytorch-CycleGAN-and-pix2pix
framework.

What it does:
 - Takes an input directory containing 'setA' and 'setB' folders.
 - Randomly shuffles the list of all image files.
 - Creates a new output directory with the standard CycleGAN folder structure:
   (trainA, trainB, valA, valB, testA, testB).
 - Copies the files into the correct subdirectories according to the specified ratios.
 - The critical rule is maintained: if an image from setA goes to trainA, its
   correspondingly named image from setB goes to trainB.

Usage:
  python split_cyclegan_dataset.py --input ./cyclegan_data --output ./final_dataset --ratios 0.8,0.1,0.1
"""

import argparse
import os
from pathlib import Path
import random
import shutil
import sys

def split_dataset(input_dir: Path, output_dir: Path, ratios: list, seed: int):
    """
    Finds paired images, shuffles them, and splits them into train, val, and test sets.
    """
    # 1. Validate inputs
    print("--- Starting Dataset Split ---")
    random.seed(seed)
    print(f"Using random seed: {seed}")

    dir_a = input_dir / "setA"
    dir_b = input_dir / "setB"

    if not dir_a.is_dir() or not dir_b.is_dir():
        print(f"Error: Input directory '{input_dir}' must contain 'setA' and 'setB' subfolders.")
        sys.exit(1)

    if output_dir.exists():
        print(f"Error: Output directory '{output_dir}' already exists. Please remove it or choose a different name.")
        sys.exit(1)

    # 2. Find all image pairs
    print(f"Searching for image pairs in '{dir_a}' and '{dir_b}'...")
    # We assume the filenames in setA are the master list
    filenames = sorted([p.name for p in dir_a.iterdir() if p.is_file()])
    
    # Sanity check: ensure all files in setA also exist in setB
    missing_files = [fname for fname in filenames if not (dir_b / fname).exists()]
    if missing_files:
        print(f"Error: Mismatch found! {len(missing_files)} files exist in 'setA' but not in 'setB'.")
        print("First 5 missing files:", missing_files[:5])
        sys.exit(1)

    total_pairs = len(filenames)
    if total_pairs == 0:
        print("Error: No image files found in 'setA'.")
        sys.exit(1)
        
    print(f"Found {total_pairs} total image pairs.")

    # 3. Shuffle and split the list of filenames
    random.shuffle(filenames)

    train_ratio, val_ratio, test_ratio = ratios
    train_count = int(total_pairs * train_ratio)
    val_count = int(total_pairs * val_ratio)
    # The rest go to test to account for any rounding
    test_count = total_pairs - train_count - val_count

    train_files = filenames[:train_count]
    val_files = filenames[train_count : train_count + val_count]
    test_files = filenames[train_count + val_count :]

    splits = {
        "train": train_files,
        "val": val_files,
        "test": test_files
    }
    
    # 4. Create the output directory structure
    print("Creating output directory structure...")
    for split_name in splits.keys():
        os.makedirs(output_dir / f"{split_name}A", exist_ok=True)
        os.makedirs(output_dir / f"{split_name}B", exist_ok=True)

    # 5. Copy files to their new homes
    print("Copying files...")
    for split_name, file_list in splits.items():
        if not file_list:
            print(f"Warning: No files allocated for the '{split_name}' set.")
            continue
            
        print(f"  Copying {len(file_list)} pairs to '{split_name}' set...")
        for filename in file_list:
            # Copy from setA to the correct split folder (trainA, valA, or testA)
            src_a = dir_a / filename
            dst_a = output_dir / f"{split_name}A" / filename
            shutil.copy2(src_a, dst_a)

            # Copy from setB to the correct split folder (trainB, valB, or testB)
            src_b = dir_b / filename
            dst_b = output_dir / f"{split_name}B" / filename
            shutil.copy2(src_b, dst_b)
            
    # 6. Print the final summary
    print("\n--- Split Summary ---")
    print(f"Total image pairs processed: {total_pairs}")
    print(f"Training pairs (trainA/B):  {len(train_files)}")
    print(f"Validation pairs (valA/B):   {len(val_files)}")
    print(f"Test pairs (testA/B):        {len(test_files)}")
    print("---------------------")
    print(f"\n✅ Successfully created split dataset at: '{output_dir}'")

def parse_ratios(ratio_str: str) -> list:
    """Helper function to parse and validate the ratio string."""
    try:
        ratios = [float(r.strip()) for r in ratio_str.split(',')]
        if len(ratios) != 3:
            raise argparse.ArgumentTypeError("Ratios must be three comma-separated numbers (train,val,test).")
        if not abs(sum(ratios) - 1.0) < 1e-8:
            raise argparse.ArgumentTypeError(f"Ratios must sum to 1.0, but they sum to {sum(ratios)}.")
        return ratios
    except ValueError:
        raise argparse.ArgumentTypeError("Ratios must be valid numbers.")

def main():
    parser = argparse.ArgumentParser(description="Split a paired CycleGAN dataset into train/val/test sets.")
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Path to the input directory containing 'setA' and 'setB' folders."
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
        help="Path to the new output directory where the split dataset will be created."
    )
    parser.add_argument(
        "--ratios",
        "-r",
        type=parse_ratios,
        default="0.8,0.1,0.1",
        help="Train, validation, and test split ratios as three comma-separated values (e.g., '0.8,0.1,0.1'). Must sum to 1."
    )
    parser.add_argument(
        "--seed",
        "-s",
        type=int,
        default=42,
        help="Random seed for shuffling to ensure reproducible splits."
    )
    args = parser.parse_args()
    
    split_dataset(args.input, args.output, args.ratios, args.seed)

if __name__ == "__main__":
    main()