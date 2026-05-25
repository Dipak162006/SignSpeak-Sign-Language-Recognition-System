import os
import cv2
import time
import argparse
from tqdm import tqdm
import mediapipe as mp

def create_directories(base_path, classes):
    """Create directories for each class if they don't exist."""
    os.makedirs(base_path, exist_ok=True)
    for class_name in classes:
        class_dir = os.path.join(base_path, class_name)
        os.makedirs(class_dir, exist_ok=True)
        print(f"Created directory: {class_dir}")

def collect_data(output_dir, num_samples=1500, collect_interval=0.2, start_class=None):
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True, 
        max_num_hands=1, 
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5
    )
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    print("Available classes:")
    classes = [chr(i) for i in range(ord('A'), ord('Z')+1)]
    
    # If start_class is provided, start from that class
    if start_class and start_class.upper() in classes:
        start_idx = classes.index(start_class.upper())
        classes = classes[start_idx:]
        print(f"Starting from class: {start_class.upper()}")
    
    for i, cls in enumerate(classes, 1):
        print(f"{i}. {cls} (Target: {num_samples} samples)")
    
    for class_idx, class_name in enumerate(classes, 1):
        print(f"\n{'='*50}")
        print(f"Current Class: {class_name} ({class_idx}/{len(classes)})")
        print(f"Target Samples: {num_samples}")
        print("="*50)
        
        # Check how many images already exist
        class_dir = os.path.join(output_dir, class_name)
        existing_count = len([f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.jpeg', '.png'))])
        
        if existing_count >= num_samples:
            print(f"Already have {existing_count} samples for {class_name}, skipping...")
            continue
            
        samples_needed = num_samples - existing_count
        print(f"Found {existing_count} existing samples. Need {samples_needed} more.")
        
        print("\nInstructions:")
        print("1. Make the ASL sign for", class_name)
        print("2. Press 'c' to start collecting")
        print("3. Move your hand slightly between samples")
        print("4. Press 'q' to stop and move to next class")
        print("5. Press 'x' to skip this class")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to capture frame")
                continue
                
            # Display instructions
            cv2.putText(frame, f"Class: {class_name}", (20, 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Collected: {existing_count}/{num_samples}", (20, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Press 'c' to start, 'q' to quit, 'x' to skip", (20, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Show hand landmarks if detected
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)
            
            cv2.imshow('Data Collection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print(f"Moving to next class...")
                break
            elif key == ord('x'):
                print(f"Skipping class {class_name}...")
                break
            elif key == ord('c'):
                print(f"\nCollecting {samples_needed} samples for {class_name}...")
                with tqdm(total=samples_needed, desc="Progress", unit="samples") as pbar:
                    while existing_count < num_samples:
                        ret, frame = cap.read()
                        if not ret:
                            continue
                            
                        # Process frame with MediaPipe
                        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        
                        # Only save if hand is detected
                        if results.multi_hand_landmarks:
                            # Save the image
                            timestamp = int(time.time() * 1000)  # More precise timestamp
                            img_path = os.path.join(class_dir, f"{class_name}_{timestamp}.jpg")
                            
                            # Draw landmarks on the saved image
                            display_frame = frame.copy()
                            for hand_landmarks in results.multi_hand_landmarks:
                                mp.solutions.drawing_utils.draw_landmarks(
                                    display_frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)
                            
                            # Save the image with landmarks
                            cv2.imwrite(img_path, display_frame)
                            
                            # Show countdown
                            remaining = num_samples - existing_count - 1
                            cv2.putText(display_frame, f"Collected: {existing_count + 1}/{num_samples}", 
                                       (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            cv2.putText(display_frame, f"Remaining: {remaining}", 
                                       (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            cv2.imshow('Data Collection', display_frame)
                            
                            existing_count += 1
                            pbar.update(1)
                            
                            # Small delay to ensure unique filenames
                            time.sleep(collect_interval)
                            
                            # Check for early exit
                            if cv2.waitKey(1) & 0xFF == ord('q'):
                                print("\nStopping collection...")
                                break
                
                print(f"\nFinished collecting {existing_count} samples for {class_name}")
                break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\nData collection completed!")

if __name__ == "__main__":
    # Ensure data is stored in sign_translator/data/raw
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    default_output_dir = os.path.join(project_root, 'data', 'raw')

    parser = argparse.ArgumentParser(description='Collect ASL dataset')
    parser.add_argument('--output_dir', type=str, default=default_output_dir, 
                       help='Directory to save collected images')
    parser.add_argument('--num_samples', type=int, default=2500, 
                       help='Number of samples to collect per class')
    parser.add_argument('--start_class', type=str, default=None,
                       help='Start from this class (e.g., "A", "B", etc.)')
    args = parser.parse_args()
    
    classes = [chr(i) for i in range(ord('A'), ord('Z')+1)]
    create_directories(args.output_dir, classes)
    collect_data(args.output_dir, args.num_samples, start_class=args.start_class)