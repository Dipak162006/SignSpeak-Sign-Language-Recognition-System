import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import mediapipe as mp
from sklearn.model_selection import train_test_split
import json
import logging
from typing import Dict, List, Tuple, Optional, Union

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def setup_mediapipe() -> mp.solutions.hands.Hands:
    """Initialize and return MediaPipe Hands instance."""
    return mp.solutions.hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

def extract_hand_landmarks(image_path: str, hands: mp.solutions.hands.Hands) -> Optional[np.ndarray]:
    """Extract hand landmarks from an image using MediaPipe.
    
    Args:
        image_path: Path to the input image
        hands: Initialized MediaPipe Hands instance
        
    Returns:
        Numpy array of hand landmarks or None if no hand is detected
    """
    try:
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            logger.warning(f"Could not read image: {image_path}")
            return None
            
        # Convert to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
        results = hands.process(image_rgb)
        
        if results.multi_hand_landmarks:
            # Get the first (and only) hand's landmarks
            hand_landmarks = results.multi_hand_landmarks[0]
            
            # Extract x, y, z coordinates of all 21 landmarks
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
                
            return np.array(landmarks, dtype=np.float32)
        return None
        
    except Exception as e:
        logger.error(f"Error processing image {image_path}: {str(e)}")
        return None

def process_image_batch(image_paths: List[str], hands: mp.solutions.hands.Hands) -> Tuple[List[np.ndarray], List[int], List[str]]:
    """Process a batch of images and extract hand landmarks.
    
    Args:
        image_paths: List of image paths to process
        hands: Initialized MediaPipe Hands instance
        
    Returns:
        Tuple of (landmarks, labels, processed_files)
    """
    landmarks_list = []
    labels_list = []
    processed_files = []
    
    for img_path in tqdm(image_paths, desc="Processing images"):
        # Extract class name from directory name
        class_name = os.path.basename(os.path.dirname(img_path))
        
        # Extract landmarks
        landmarks = extract_hand_landmarks(img_path, hands)
        
        if landmarks is not None:
            landmarks_list.append(landmarks)
            labels_list.append(class_name)
            processed_files.append(os.path.basename(img_path))
            
    return landmarks_list, labels_list, processed_files

def create_dataset(
    data_dir: str,
    output_dir: str,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    batch_size: int = 100
) -> Dict[str, Union[np.ndarray, Dict[str, int]]]:
    """Create train/validation/test datasets from raw images.
    
    Args:
        data_dir: Directory containing class subdirectories with images
        output_dir: Directory to save processed data
        test_size: Proportion of data for testing
        val_size: Proportion of training data for validation
        random_state: Random seed for reproducibility
        batch_size: Number of images to process in each batch
        
    Returns:
        Dictionary containing datasets and class mapping
    """
    # Initialize MediaPipe Hands
    mp_hands = setup_mediapipe()
    
    # Get list of class directories
    class_dirs = sorted([
        d for d in os.listdir(data_dir) 
        if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith('.')
    ])
    
    if not class_dirs:
        raise ValueError(f"No class directories found in {data_dir}")
    
    class_to_idx = {cls: i for i, cls in enumerate(class_dirs)}
    logger.info(f"Found {len(class_dirs)} classes: {', '.join(class_dirs)}")
    
    # Collect all image paths with their corresponding labels
    all_image_paths = []
    all_labels = []
    
    for class_name in class_dirs:
        class_dir = os.path.join(data_dir, class_name)
        image_files = [
            os.path.join(class_dir, f) for f in os.listdir(class_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        
        if not image_files:
            logger.warning(f"No images found in {class_dir}")
            continue
            
        all_image_paths.extend(image_files)
        all_labels.extend([class_name] * len(image_files))
    
    if not all_image_paths:
        raise ValueError("No valid images found in the dataset")
    
    logger.info(f"Found {len(all_image_paths)} images in total")
    
    # Process images in batches
    all_landmarks = []
    processed_labels = []
    processed_files = []
    
    for i in range(0, len(all_image_paths), batch_size):
        batch_paths = all_image_paths[i:i + batch_size]
        landmarks_batch, labels_batch, files_batch = process_image_batch(batch_paths, mp_hands)
        
        all_landmarks.extend(landmarks_batch)
        processed_labels.extend(labels_batch)
        processed_files.extend(files_batch)
    
    # Convert to numpy arrays
    X = np.array(all_landmarks)
    y = np.array([class_to_idx[cls] for cls in processed_labels])
    
    if len(X) == 0:
        raise ValueError("No valid hand landmarks were extracted from the images")
    
    # Split into train, validation, and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, 
        test_size=val_size/(1-test_size), 
        random_state=random_state, 
        stratify=y_train
    )
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save datasets
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(output_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test)
    np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(output_dir, 'y_val.npy'), y_val)
    np.save(os.path.join(output_dir, 'y_test.npy'), y_test)
    
    # Save class mapping and processed files
    with open(os.path.join(output_dir, 'class_mapping.json'), 'w') as f:
        json.dump(class_to_idx, f, indent=2)
    
    with open(os.path.join(output_dir, 'processed_files.txt'), 'w') as f:
        f.write('\n'.join(processed_files))
    
    logger.info(f"Dataset created with {len(X)} samples")
    logger.info(f"Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    
    return {
        'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
        'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
        'class_to_idx': class_to_idx
    }

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Preprocess ASL dataset')
    parser.add_argument('--data_dir', type=str, default='data/raw', 
                       help='Directory containing raw images')
    parser.add_argument('--output_dir', type=str, default='data/processed',
                       help='Directory to save processed data')
    parser.add_argument('--test_size', type=float, default=0.2,
                       help='Proportion of data for testing')
    parser.add_argument('--val_size', type=float, default=0.1,
                       help='Proportion of training data for validation')
    parser.add_argument('--batch_size', type=int, default=100,
                       help='Number of images to process in each batch')
    args = parser.parse_args()
    
    try:
        create_dataset(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            test_size=args.test_size,
            val_size=args.val_size,
            batch_size=args.batch_size
        )
        logger.info("Dataset preprocessing completed successfully!")
    except Exception as e:
        logger.error(f"Error during dataset preprocessing: {str(e)}")
        raise