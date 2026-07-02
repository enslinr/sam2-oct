#!/usr/bin/env python3
"""
Pre-generate file lists for img_unchanged and mask_unchanged folders.

This script scans dataset directories and creates JSON file lists that can be
used by combined_dataset_superset.py as a faster alternative to runtime 
os.scandir() discovery on cluster file systems.

Usage:
    python generate_file_lists.py --datasets-path /path/to/2_processed_data
    
    # Or for a specific dataset:
    python generate_file_lists.py --datasets-path /path/to/2_processed_data --dataset NR206
    
The script will create a `file_list.json` file in each img_unchanged and 
mask_unchanged folder containing a sorted list of image filenames.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Optional, Set
import logging

# Image extensions to include (matching combined_dataset_superset.py)
IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Default filename for generated file lists
FILE_LIST_NAME = "file_list.json"


def scan_directory_for_images(directory: Path) -> List[str]:
    """
    Scan a directory for image files and return sorted list of filenames.
    
    Args:
        directory: Path to the directory to scan
        
    Returns:
        Sorted list of image filenames (not full paths, just names)
    """
    if not directory.exists():
        logging.warning(f"Directory does not exist: {directory}")
        return []
    
    if not directory.is_dir():
        logging.warning(f"Path is not a directory: {directory}")
        return []
    
    image_files = []
    for entry in os.scandir(directory):
        if entry.is_file():
            ext = os.path.splitext(entry.name)[1].lower()
            if ext in IMAGE_EXTENSIONS:
                image_files.append(entry.name)
    
    return sorted(image_files)


def generate_file_list(directory: Path, force: bool = False) -> bool:
    """
    Generate a file_list.json for a directory containing images.
    
    Args:
        directory: Path to the directory (img_unchanged or mask_unchanged)
        force: If True, overwrite existing file_list.json
        
    Returns:
        True if file list was generated, False otherwise
    """
    output_path = directory / FILE_LIST_NAME
    
    if output_path.exists() and not force:
        logging.info(f"  Skipping (already exists): {output_path}")
        return False
    
    image_files = scan_directory_for_images(directory)
    
    if not image_files:
        logging.warning(f"  No image files found in: {directory}")
        return False
    
    # Create the file list JSON
    file_list_data = {
        "directory": str(directory),
        "count": len(image_files),
        "extensions": sorted(list(IMAGE_EXTENSIONS)),
        "files": image_files,
    }
    
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(file_list_data, f, indent=2)
        logging.info(f"  Created: {output_path} ({len(image_files)} files)")
        return True
    except Exception as e:
        logging.error(f"  Failed to write {output_path}: {e}")
        return False


def find_target_directories(base_path: Path, dataset_filter: Optional[str] = None) -> List[Path]:
    """
    Find all img_unchanged and mask_unchanged directories under the base path.
    
    Args:
        base_path: Root path to search
        dataset_filter: Optional dataset name to filter (e.g., "NR206")
        
    Returns:
        List of paths to img_unchanged and mask_unchanged directories
    """
    target_dirs = []
    target_names = {"img_unchanged", "mask_unchanged"}
    
    # Walk through the directory tree
    for root, dirs, files in os.walk(base_path):
        root_path = Path(root)
        
        # Check if this directory matches our target names
        if root_path.name in target_names:
            # If dataset filter is specified, check if path contains it
            if dataset_filter:
                if dataset_filter.lower() not in str(root_path).lower():
                    continue
            target_dirs.append(root_path)
    
    return sorted(target_dirs)


def process_datasets_path(
    datasets_path: Path,
    dataset_filter: Optional[str] = None,
    force: bool = False,
    dry_run: bool = False,
) -> dict:
    """
    Process all img_unchanged and mask_unchanged directories under datasets_path.
    
    Args:
        datasets_path: Root path containing dataset folders
        dataset_filter: Optional dataset name to process only
        force: If True, overwrite existing file lists
        dry_run: If True, only show what would be done
        
    Returns:
        Statistics dictionary
    """
    stats = {
        "directories_found": 0,
        "file_lists_created": 0,
        "file_lists_skipped": 0,
        "errors": 0,
    }
    
    if not datasets_path.exists():
        logging.error(f"Datasets path does not exist: {datasets_path}")
        return stats
    
    logging.info(f"Scanning for target directories under: {datasets_path}")
    target_dirs = find_target_directories(datasets_path, dataset_filter)
    stats["directories_found"] = len(target_dirs)
    
    if not target_dirs:
        logging.warning("No img_unchanged or mask_unchanged directories found!")
        return stats
    
    logging.info(f"Found {len(target_dirs)} target directories")
    
    for directory in target_dirs:
        logging.info(f"Processing: {directory}")
        
        if dry_run:
            image_count = len(scan_directory_for_images(directory))
            logging.info(f"  [DRY RUN] Would create file list with {image_count} files")
            continue
        
        try:
            if generate_file_list(directory, force=force):
                stats["file_lists_created"] += 1
            else:
                stats["file_lists_skipped"] += 1
        except Exception as e:
            logging.error(f"  Error processing {directory}: {e}")
            stats["errors"] += 1
    
    return stats


def load_file_list(directory: Path) -> Optional[List[str]]:
    """
    Load a pre-generated file list from a directory.
    
    This function is intended to be used by combined_dataset_superset.py
    to quickly load file lists instead of using os.scandir().
    
    Args:
        directory: Path to directory containing file_list.json
        
    Returns:
        List of filenames if file_list.json exists, None otherwise
    """
    file_list_path = directory / FILE_LIST_NAME
    
    if not file_list_path.exists():
        return None
    
    try:
        with open(file_list_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get("files", [])
    except Exception:
        return None


def get_image_files_fast(directory: Path) -> List[Path]:
    """
    Get list of image files from a directory, preferring pre-generated file list.
    
    This function should be used in combined_dataset_superset.py instead of
    the current os.scandir() approach.
    
    Args:
        directory: Path to img_unchanged or mask_unchanged directory
        
    Returns:
        List of Path objects for image files in the directory
    """
    # Try to load pre-generated file list first
    file_list = load_file_list(directory)
    
    if file_list is not None:
        # Use pre-generated list
        return [directory / filename for filename in file_list]
    
    # Fall back to scanning (for backwards compatibility)
    return [
        Path(entry.path) for entry in os.scandir(directory)
        if entry.is_file() and os.path.splitext(entry.name)[1].lower() in IMAGE_EXTENSIONS
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Generate file lists for img_unchanged and mask_unchanged directories.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Generate file lists for all datasets
    python generate_file_lists.py --datasets-path /path/to/2_processed_data
    
    # Generate file lists for a specific dataset
    python generate_file_lists.py --datasets-path /path/to/2_processed_data --dataset NR206
    
    # Force regenerate all file lists
    python generate_file_lists.py --datasets-path /path/to/2_processed_data --force
    
    # Dry run - show what would be done
    python generate_file_lists.py --datasets-path /path/to/2_processed_data --dry-run
        """
    )
    
    parser.add_argument(
        "--datasets-path",
        type=Path,
        required=True,
        help="Root path to processed datasets (e.g., /path/to/2_processed_data)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Process only a specific dataset (e.g., NR206, Glaucoma, HCMS)"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing file_list.json files"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without creating files"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    logging.info("=" * 60)
    logging.info("File List Generator for Dataset Directories")
    logging.info("=" * 60)
    
    # Process datasets
    stats = process_datasets_path(
        datasets_path=args.datasets_path,
        dataset_filter=args.dataset,
        force=args.force,
        dry_run=args.dry_run,
    )
    
    # Print summary
    logging.info("=" * 60)
    logging.info("Summary:")
    logging.info(f"  Directories found: {stats['directories_found']}")
    logging.info(f"  File lists created: {stats['file_lists_created']}")
    logging.info(f"  File lists skipped: {stats['file_lists_skipped']}")
    logging.info(f"  Errors: {stats['errors']}")
    logging.info("=" * 60)
    
    if args.dry_run:
        logging.info("DRY RUN completed - no files were created")
    
    # Exit with error code if there were errors
    sys.exit(1 if stats['errors'] > 0 else 0)


if __name__ == "__main__":
    main()
