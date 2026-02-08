"""
Evaluation metrics and visualization utilities for sentiment analysis models.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)


class ModelEvaluator:
    """
    Comprehensive model evaluation for sentiment analysis.
    
    Parameters:
    -----------
    class_names : List[str]
        Names of sentiment classes
    """
    
    def __init__(self, class_names: List[str] = ['negative', 'neutral', 'positive']):
        self.class_names = class_names
        self.results = {}
    
    def evaluate(self, 
                y_true: np.ndarray, 
                y_pred: np.ndarray,
                y_pred_proba: Optional[np.ndarray] = None,
                model_name: str = 'Model') -> Dict:
        """
        Evaluate model performance.
        
        Parameters:
        -----------
        y_true : np.ndarray
            True labels
        y_pred : np.ndarray
            Predicted labels
        y_pred_proba : np.ndarray, optional
            Predicted probabilities
        model_name : str
            Name of the model
            
        Returns:
        --------
        Dict
            Dictionary containing evaluation metrics
        """
        
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        # Store results
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'precision_per_class': precision_per_class,
            'recall_per_class': recall_per_class,
            'f1_per_class': f1_per_class,
            'confusion_matrix': confusion_matrix(y_true, y_pred)
        }
        
        # Add probabilities if provided
        if y_pred_proba is not None:
            results['y_pred_proba'] = y_pred_proba
        
        self.results[model_name] = results
        
        return results
    
    def print_report(self, model_name: str):
        """
        Print classification report.
        
        Parameters:
        -----------
        model_name : str
            Name of the model to report
        """
        if model_name not in self.results:
            print(f"No results found for {model_name}")
            return
        
        results = self.results[model_name]
        
        print(f"\n{'='*60}")
        print(f"Evaluation Report: {model_name}")
        print(f"{'='*60}")
        print(f"Accuracy:  {results['accuracy']:.4f}")
        print(f"Precision: {results['precision']:.4f}")
        print(f"Recall:    {results['recall']:.4f}")
        print(f"F1-Score:  {results['f1_score']:.4f}")
        print(f"\nPer-Class Metrics:")
        print(f"{'-'*60}")
        
        for i, class_name in enumerate(self.class_names):
            if i < len(results['precision_per_class']):
                print(f"{class_name:>10} - Precision: {results['precision_per_class'][i]:.4f}, "
                      f"Recall: {results['recall_per_class'][i]:.4f}, "
                      f"F1: {results['f1_per_class'][i]:.4f}")
    
    def plot_confusion_matrix(self, 
                            model_name: str,
                            save_path: Optional[str] = None,
                            figsize: Tuple[int, int] = (8, 6)):
        """
        Plot confusion matrix.
        
        Parameters:
        -----------
        model_name : str
            Name of the model
        save_path : str, optional
            Path to save the plot
        figsize : tuple
            Figure size
        """
        if model_name not in self.results:
            print(f"No results found for {model_name}")
            return
        
        cm = self.results[model_name]['confusion_matrix']
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names,
                   yticklabels=self.class_names)
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def plot_metrics_comparison(self, 
                               metric: str = 'f1_score',
                               save_path: Optional[str] = None,
                               figsize: Tuple[int, int] = (10, 6)):
        """
        Compare metrics across all models.
        
        Parameters:
        -----------
        metric : str
            Metric to compare ('accuracy', 'precision', 'recall', 'f1_score')
        save_path : str, optional
            Path to save the plot
        figsize : tuple
            Figure size
        """
        if not self.results:
            print("No results available for comparison")
            return
        
        model_names = list(self.results.keys())
        metric_values = [self.results[name][metric] for name in model_names]
        
        plt.figure(figsize=figsize)
        bars = plt.bar(model_names, metric_values, color='steelblue', alpha=0.7)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}',
                    ha='center', va='bottom')
        
        plt.title(f'{metric.replace("_", " ").title()} Comparison')
        plt.ylabel(metric.replace("_", " ").title())
        plt.xlabel('Model')
        plt.xticks(rotation=45, ha='right')
        plt.ylim(0, 1.0)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison plot saved to {save_path}")
        
        plt.show()
    
    def plot_per_class_metrics(self,
                              save_path: Optional[str] = None,
                              figsize: Tuple[int, int] = (12, 8)):
        """
        Plot per-class metrics for all models.
        
        Parameters:
        -----------
        save_path : str, optional
            Path to save the plot
        figsize : tuple
            Figure size
        """
        if not self.results:
            print("No results available")
            return
        
        metrics = ['precision_per_class', 'recall_per_class', 'f1_per_class']
        metric_names = ['Precision', 'Recall', 'F1-Score']
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        for idx, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
            ax = axes[idx]
            
            x = np.arange(len(self.class_names))
            width = 0.8 / len(self.results)
            
            for i, (model_name, results) in enumerate(self.results.items()):
                values = results[metric]
                offset = (i - len(self.results)/2 + 0.5) * width
                ax.bar(x + offset, values, width, label=model_name, alpha=0.8)
            
            ax.set_xlabel('Class')
            ax.set_ylabel(metric_name)
            ax.set_title(f'{metric_name} by Class')
            ax.set_xticks(x)
            ax.set_xticklabels(self.class_names)
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Per-class metrics plot saved to {save_path}")
        
        plt.show()
    
    def create_results_table(self) -> pd.DataFrame:
        """
        Create a summary table of all results.
        
        Returns:
        --------
        pd.DataFrame
            Summary table
        """
        if not self.results:
            return pd.DataFrame()
        
        data = []
        for model_name, results in self.results.items():
            data.append({
                'Model': model_name,
                'Accuracy': results['accuracy'],
                'Precision': results['precision'],
                'Recall': results['recall'],
                'F1-Score': results['f1_score']
            })
        
        df = pd.DataFrame(data)
        df = df.sort_values('F1-Score', ascending=False)
        
        return df
    
    def save_results(self, filepath: str):
        """
        Save evaluation results to CSV.
        
        Parameters:
        -----------
        filepath : str
            Path to save results
        """
        df = self.create_results_table()
        df.to_csv(filepath, index=False)
        print(f"Results saved to {filepath}")


def plot_training_history(history, 
                         save_path: Optional[str] = None,
                         figsize: Tuple[int, int] = (12, 4)):
    """
    Plot training history for deep learning models.
    
    Parameters:
    -----------
    history : keras.History
        Training history object
    save_path : str, optional
        Path to save the plot
    figsize : tuple
        Figure size
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Plot accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    if 'val_accuracy' in history.history:
        axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Plot loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    if 'val_loss' in history.history:
        axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
    
    plt.show()


def analyze_misclassifications(X_test: List[str],
                              y_true: np.ndarray,
                              y_pred: np.ndarray,
                              class_names: List[str],
                              n_examples: int = 5) -> pd.DataFrame:
    """
    Analyze misclassified examples.
    
    Parameters:
    -----------
    X_test : List[str]
        Test texts
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    class_names : List[str]
        Class names
    n_examples : int
        Number of examples to show per class
        
    Returns:
    --------
    pd.DataFrame
        Misclassification analysis
    """
    misclassified_mask = y_true != y_pred
    misclassified_indices = np.where(misclassified_mask)[0]
    
    examples = []
    
    for idx in misclassified_indices[:n_examples * len(class_names)]:
        examples.append({
            'Text': X_test[idx][:100] + '...' if len(X_test[idx]) > 100 else X_test[idx],
            'True Label': class_names[y_true[idx]],
            'Predicted Label': class_names[y_pred[idx]]
        })
    
    return pd.DataFrame(examples)
