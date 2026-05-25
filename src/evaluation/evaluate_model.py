import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import json
import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional, Any

# Custom Transformer Block
class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim=128, num_heads=4, ff_dim=512, rate=0.1):
        super().__init__()
        self.att = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, 
            key_dim=embed_dim//num_heads  # This ensures proper dimension splitting
        )
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(ff_dim, activation="relu"),
            tf.keras.layers.Dense(embed_dim),
        ])
        self.layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = tf.keras.layers.Dropout(rate)
        self.dropout2 = tf.keras.layers.Dropout(rate)

    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

def load_model_with_custom_objects(model_path: str) -> tf.keras.Model:
    """Load model with custom objects including TransformerBlock."""
    custom_objects = {
        'TransformerBlock': TransformerBlock,
        # Add other custom objects here if needed
    }
    try:
        model = tf.keras.models.load_model(
            model_path,
            custom_objects=custom_objects,
            compile=False
        )
        # Recompile the model with standard settings
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        return model
    except Exception as e:
        raise ValueError(f"Error loading model: {str(e)}")

def find_latest_model(models_dir: str = 'models') -> Optional[str]:
    """Find the most recent model directory."""
    try:
        model_dirs = [d for d in Path(models_dir).iterdir() if d.is_dir() and d.name.startswith('model_')]
        if not model_dirs:
            return None
        latest_model_dir = max(model_dirs, key=os.path.getmtime)
        model_path = latest_model_dir / 'best_model.h5'
        return str(model_path) if model_path.exists() else None
    except Exception:
        return None

def load_data(data_dir: str) -> Tuple[np.ndarray, np.ndarray, list]:
    """Load test data and class mapping with error handling."""
    try:
        data_dir = Path(data_dir)
        X_test = np.load(data_dir / 'X_test.npy')
        y_test = np.load(data_dir / 'y_test.npy')
        
        with open(data_dir / 'class_mapping.json', 'r') as f:
            class_mapping = json.load(f)
        
        # Debug: Print the class mapping to understand its structure
        print("\nClass mapping structure:")
        print(f"Type: {type(class_mapping)}")
        print(f"Keys: {list(class_mapping.keys())[:5]}...")  # Print first 5 keys
        print(f"Values: {list(class_mapping.values())[:5]}...")  # Print first 5 values
        
        # Handle different class mapping formats
        if all(isinstance(k, str) and k.isdigit() for k in class_mapping.keys()):
            # Case 1: Keys are string numbers like {"0": "A", "1": "B", ...}
            idx_to_class = {int(k): v for k, v in class_mapping.items()}
            class_names = [idx_to_class[i] for i in range(len(class_mapping))]
        elif all(isinstance(k, str) for k in class_mapping.keys()):
            # Case 2: Keys are class names like {"A": 0, "B": 1, ...}
            class_to_idx = class_mapping
            idx_to_class = {v: k for k, v in class_to_idx.items()}
            class_names = [idx_to_class[i] for i in range(len(class_mapping))]
        elif all(isinstance(k, int) for k in class_mapping.keys()):
            # Case 3: Keys are already integers like {0: "A", 1: "B", ...}
            class_names = [class_mapping[i] for i in range(len(class_mapping))]
        else:
            # Case 4: Unknown format, try to use values as class names
            class_names = list(class_mapping.values())
        
        print(f"\nFound {len(class_names)} classes: {class_names[:10]}{'...' if len(class_names) > 10 else ''}")
        return X_test, y_test, class_names
        
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"Missing required files in {data_dir}. "
            "Make sure to run preprocessing first."
        ) from e
    except Exception as e:
        raise RuntimeError(f"Error loading data: {str(e)}") from e

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list,
    output_path: str
) -> None:
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    
    # Create heatmap
    sns.heatmap(
        cm, 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False
    )
    
    # Customize plot
    plt.title('Confusion Matrix', fontsize=16)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(fontsize=8)
    
    # Save figure
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def evaluate_model(
    model_path: str,
    data_dir: str,
    output_dir: str = 'evaluation'
) -> Dict[str, Any]:
    """Evaluate the trained model on test data."""
    try:
        # Create output directory
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load test data
        print(f"Loading test data from {data_dir}...")
        X_test, y_test, class_names = load_data(data_dir)
        
        # Load model
        print(f"Loading model from {model_path}...")
        model = load_model_with_custom_objects(model_path)
        
        # Make predictions
        print("Making predictions...")
        y_pred_probs = model.predict(X_test, verbose=1)
        y_pred = np.argmax(y_pred_probs, axis=1)
        
        # Calculate accuracy
        accuracy = np.mean(y_pred == y_test)
        print(f"\nTest Accuracy: {accuracy:.4f}")
        
        # Generate classification report
        report = classification_report(
            y_test,
            y_pred,
            target_names=class_names,
            output_dict=True
        )
        
        # Save classification report as JSON
        report_path = output_dir / 'classification_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=4)
        
        # Save classification report as markdown
        report_md_path = output_dir / 'classification_report.md'
        with open(report_md_path, 'w') as f:
            # Write header
            f.write("# Classification Report\n\n")
            f.write(f"**Model:** {Path(model_path).name}\n")
            f.write(f"**Test Accuracy:** {accuracy:.4f}\n\n")
            
            # Write metrics per class
            f.write("## Per-class Metrics\n")
            f.write("| Class | Precision | Recall | F1-Score | Support |\n")
            f.write("|-------|-----------|--------|-----------|---------|\n")
            
            for class_name in class_names:
                metrics = report[class_name]
                f.write(
                    f"| {class_name} | {metrics['precision']:.4f} | "
                    f"{metrics['recall']:.4f} | {metrics['f1-score']:.4f} | "
                    f"{metrics['support']} |\n"
                )
            
            # Write averages
            f.write("\n## Averages\n")
            f.write("| Type | Precision | Recall | F1-Score | Support |\n")
            f.write("|------|-----------|--------|-----------|---------|\n")
            for avg_type in ['weighted avg', 'macro avg']:
                metrics = report[avg_type]
                f.write(
                    f"| {avg_type} | {metrics['precision']:.4f} | "
                    f"{metrics['recall']:.4f} | {metrics['f1-score']:.4f} | "
                    f"{metrics['support']} |\n"
                )
        
        # Plot confusion matrix
        print("Generating confusion matrix...")
        cm_path = output_dir / 'confusion_matrix.png'
        plot_confusion_matrix(y_test, y_pred, class_names, cm_path)
        
        print(f"\nEvaluation complete! Results saved to {output_dir.absolute()}")
        print(f"- Classification report: {report_md_path.absolute()}")
        print(f"- Confusion matrix: {cm_path.absolute()}")
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix_path': str(cm_path)
        }
        
    except Exception as e:
        print(f"\nError during evaluation: {str(e)}")
        raise

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Evaluate ASL recognition model')
    parser.add_argument('--model_path', type=str, help='Path to the trained model')
    parser.add_argument('--data_dir', type=str, default='data/processed',
                      help='Directory containing test data')
    parser.add_argument('--output_dir', type=str, default='evaluation',
                      help='Directory to save evaluation results')
    
    args = parser.parse_args()
    
    # Find model if not specified
    model_path = args.model_path
    if model_path is None:
        print("No model path provided. Searching for latest model...")
        model_path = find_latest_model()
        if model_path is None:
            print("Error: No model found. Please train a model first or specify the path manually.")
            print("To train a model, run: python src/training/train_model.py")
            return
        print(f"Using latest model at: {model_path}")
    
    # Run evaluation
    try:
        results = evaluate_model(
            model_path=model_path,
            data_dir=args.data_dir,
            output_dir=args.output_dir
        )
    except Exception as e:
        print(f"\nEvaluation failed: {str(e)}")
        print("\nPossible solutions:")
        print("1. Make sure the model was trained with the same architecture")
        print("2. Check if all custom layers are properly defined")
        print("3. Try retraining the model with: python src/training/train_model.py")
        print("4. Verify the data directory contains the required files (X_test.npy, y_test.npy, class_mapping.json)")

if __name__ == "__main__":
    main()