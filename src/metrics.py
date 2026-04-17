import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, log_loss
import matplotlib.pyplot as plt
import time

class MetricsEvaluator:
    """
    Comprehensive metrics evaluation for deepfake detection
    Includes Accuracy, Log-Loss, Confusion Matrix, and Inference Time
    """
    
    def __init__(self):
        self.results = {}
    
    def calculate_accuracy(self, y_true, y_pred):
        """Calculate accuracy score"""
        accuracy = accuracy_score(y_true, y_pred)
        return accuracy
    
    def calculate_log_loss(self, y_true, y_pred_proba):
        """
        Calculate log loss (measures certainty of predictions)
        Lower is better. Penalizes confident wrong predictions.
        """
        # Clip probabilities to avoid log(0)
        y_pred_proba = np.clip(y_pred_proba, 1e-15, 1 - 1e-15)
        loss = log_loss(y_true, y_pred_proba)
        return loss
    
    def calculate_confusion_matrix(self, y_true, y_pred):
        """
        Calculate confusion matrix
        TP, FP, FN, TN for detailed analysis
        """
        cm = confusion_matrix(y_true, y_pred)
        
        # Extract metrics
        tn = cm[0, 0]  # True Negatives (Real correctly identified)
        fp = cm[0, 1]  # False Positives (Real identified as Fake)
        fn = cm[1, 0]  # False Negatives (Fake identified as Real)
        tp = cm[1, 1]  # True Positives (Fake correctly identified)
        
        # Calculate derived metrics
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # True Negative Rate
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f1_score = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
        
        return {
            'confusion_matrix': cm,
            'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'precision': precision,
            'f1_score': f1_score
        }
    
    def calculate_inference_time(self, model_predict_func, batch_data, num_runs=5):
        """
        Calculate inference time (speed of prediction)
        Important for real-world deployment
        """
        times = []
        
        for _ in range(num_runs):
            start = time.time()
            model_predict_func(batch_data)
            end = time.time()
            times.append((end - start) / len(batch_data['spatial']))  # Time per image
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        
        return {
            'avg_time_per_image': avg_time,
            'std_dev': std_time,
            'fps': 1.0 / avg_time if avg_time > 0 else 0  # Frames per second
        }
    
    def evaluate(self, y_true, y_pred, y_pred_proba, inference_metrics=None):
        """
        Complete evaluation with all metrics
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (batch_size, 2)
            inference_metrics: Optional inference time metrics
        """
        
        results = {}
        
        # Accuracy
        accuracy = self.calculate_accuracy(y_true, y_pred)
        results['accuracy'] = accuracy
        
        # Log Loss
        log_loss_val = self.calculate_log_loss(y_true, y_pred_proba)
        results['log_loss'] = log_loss_val
        
        # Confusion Matrix and derived metrics
        cm_metrics = self.calculate_confusion_matrix(y_true, y_pred)
        results.update(cm_metrics)
        
        # Inference Time
        if inference_metrics:
            results['inference'] = inference_metrics
        
        self.results = results
        return results
    
    def print_report(self, results=None):
        """Print formatted evaluation report"""
        if results is None:
            results = self.results
        
        print("\n" + "="*70)
        print("DEEPFAKE DETECTION - EVALUATION METRICS")
        print("="*70)
        
        print(f"\n{'CLASSIFICATION METRICS':70}")
        print(f"  Accuracy:           {results.get('accuracy', 0):.4f}")
        print(f"  Log Loss:           {results.get('log_loss', 0):.4f}")
        print(f"  Precision:          {results.get('precision', 0):.4f}")
        print(f"  Sensitivity (TPR):  {results.get('sensitivity', 0):.4f}")
        print(f"  Specificity (TNR):  {results.get('specificity', 0):.4f}")
        print(f"  F1-Score:           {results.get('f1_score', 0):.4f}")
        
        print(f"\n{'CONFUSION MATRIX BREAKDOWN':70}")
        print(f"  True Positives (Fakes correctly identified):   {results.get('TP', 0)}")
        print(f"  True Negatives (Real correctly identified):    {results.get('TN', 0)}")
        print(f"  False Positives (Real misidentified as Fake):  {results.get('FP', 0)}")
        print(f"  False Negatives (Fake misidentified as Real):  {results.get('FN', 0)}")
        
        if 'inference' in results and results['inference']:
            inf = results['inference']
            print(f"\n{'INFERENCE PERFORMANCE':70}")
            print(f"  Avg Time per Image: {inf.get('avg_time_per_image', 0):.4f}s")
            print(f"  Std Dev:            {inf.get('std_dev', 0):.4f}s")
            print(f"  FPS:                {inf.get('fps', 0):.2f} frames/sec")
        
        print("="*70 + "\n")
    
    def plot_confusion_matrix(self, save_path=None):
        """Plot confusion matrix heatmap"""
        if 'confusion_matrix' not in self.results:
            print("No confusion matrix to plot. Run evaluate() first.")
            return
        
        cm = self.results['confusion_matrix']
        
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap='Blues')
        plt.title('Confusion Matrix - Deepfake Detection')
        plt.colorbar()
        
        labels = ['Real (0)', 'Fake (1)']
        tick_marks = np.arange(len(labels))
        plt.xticks(tick_marks, labels)
        plt.yticks(tick_marks, labels)
        
        # Add text annotations
        thresh = cm.max() / 2.
        for i, j in np.ndindex(cm.shape):
            plt.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
        
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"Confusion matrix plot saved to {save_path}")
        
        plt.show()
    
    def plot_metrics_comparison(self, metrics_by_model, save_path=None):
        """Compare metrics across different models/streams"""
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Deepfake Detection - Model Comparison', fontsize=14, fontweight='bold')
        
        model_names = list(metrics_by_model.keys())
        accuracies = [metrics_by_model[m]['accuracy'] for m in model_names]
        log_losses = [metrics_by_model[m]['log_loss'] for m in model_names]
        precisions = [metrics_by_model[m]['precision'] for m in model_names]
        f1_scores = [metrics_by_model[m]['f1_score'] for m in model_names]
        
        # Accuracy comparison
        axes[0, 0].bar(model_names, accuracies, color=['blue', 'green', 'red'])
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Model Accuracy Comparison')
        axes[0, 0].set_ylim([0, 1])
        
        # Log Loss comparison
        axes[0, 1].bar(model_names, log_losses, color=['blue', 'green', 'red'])
        axes[0, 1].set_ylabel('Log Loss (Lower is Better)')
        axes[0, 1].set_title('Model Log Loss Comparison')
        
        # Precision comparison
        axes[1, 0].bar(model_names, precisions, color=['blue', 'green', 'red'])
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].set_title('Model Precision Comparison')
        axes[1, 0].set_ylim([0, 1])
        
        # F1 Score comparison
        axes[1, 1].bar(model_names, f1_scores, color=['blue', 'green', 'red'])
        axes[1, 1].set_ylabel('F1 Score')
        axes[1, 1].set_title('Model F1 Score Comparison')
        axes[1, 1].set_ylim([0, 1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"Metrics comparison plot saved to {save_path}")
        
        plt.show()
