"""
Machine learning and deep learning models for sentiment analysis.
Includes Logistic Regression, SVM, CNN, and LSTM.
"""

import numpy as np
import pickle
from typing import Optional, List, Tuple
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional, Conv1D, GlobalMaxPooling1D
 
class LogisticRegressionClassifier:
    """
    Logistic Regression classifier for sentiment analysis.
    
    Parameters:
    -----------
    C : float, default=1.0
        Inverse of regularization strength
    max_iter : int, default=1000
        Maximum iterations
    random_state : int, default=42
        Random seed
    """
    
    def __init__(self, C: float = 1.0, max_iter: int = 1000, random_state: int = 42):
        self.model = LogisticRegression(
            C=C,
            max_iter=max_iter,
            random_state=random_state,
            multi_class='multinomial',
            solver='lbfgs'
        )
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """Train the model."""
        self.model.fit(X_train, y_train)
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        return self.model.predict_proba(X)
    
    def save(self, filepath: str):
        """Save model to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)
    
    def load(self, filepath: str):
        """Load model from file."""
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)
        return self


class SVMClassifier:
    """
    Fast Linear SVM classifier for sentiment analysis.
    """

    def __init__(self, C: float = 1.0, random_state: int = 42):
        base_svm = LinearSVC(C=C, random_state=random_state)
        self.model = CalibratedClassifierCV(base_svm)  # adds predict_proba

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def save(self, filepath: str):
        with open(filepath, "wb") as f:
            pickle.dump(self.model, f)

    def load(self, filepath: str):
        with open(filepath, "rb") as f:
            self.model = pickle.load(f)
        return self


class CNNClassifier:
    """
    Convolutional Neural Network for sentiment classification.
    
    Parameters:
    -----------
    vocab_size : int
        Vocabulary size
    embedding_dim : int, default=128
        Embedding dimension
    max_length : int, default=100
        Maximum sequence length
    num_classes : int, default=3
        Number of output classes
    filters : int, default=128
        Number of convolutional filters
    kernel_size : int, default=5
        Kernel size for convolution
    dropout : float, default=0.5
        Dropout rate
    """
    
    def __init__(self,
                 vocab_size: int,
                 embedding_dim: int = 128,
                 max_length: int = 100,
                 num_classes: int = 3,
                 filters: int = 128,
                 kernel_size: int = 5,
                 dropout: float = 0.5):
        
       
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.num_classes = num_classes
        
        # Build model using Functional API for better compatibility
        inputs = tf.keras.Input(shape=(max_length,))
        x = Embedding(input_dim=vocab_size, output_dim=embedding_dim)(inputs)
        x = Conv1D(filters, kernel_size, activation='relu')(x)
        x = GlobalMaxPooling1D()(x)
        x = Dense(128, activation='relu')(x)
        x = Dropout(dropout)(x)
        outputs = Dense(num_classes, activation='softmax')(x)
        
        self.model = tf.keras.Model(inputs=inputs, outputs=outputs)
        
        self.model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def fit(self, 
            X_train: np.ndarray, 
            y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None,
            epochs: int = 10,
            batch_size: int = 32,
            verbose: int = 1):
        """Train the model."""
        
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose
        )
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        predictions = self.model.predict(X, verbose=0)
        return np.argmax(predictions, axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        return self.model.predict(X, verbose=0)
    
    def save(self, filepath: str):
        """Save model to file."""
        self.model.save(filepath)
    
    def load(self, filepath: str):
        """Load model from file."""
        self.model = tf.keras.models.load_model(filepath)
        return self


class LSTMClassifier:
    """
    Long Short-Term Memory network for sentiment classification.
    
    Parameters:
    -----------
    vocab_size : int
        Vocabulary size
    embedding_dim : int, default=128
        Embedding dimension
    max_length : int, default=100
        Maximum sequence length
    num_classes : int, default=3
        Number of output classes
    lstm_units : int, default=128
        Number of LSTM units
    dropout : float, default=0.5
        Dropout rate
    recurrent_dropout : float, default=0.2
        Recurrent dropout rate
    """
    
    def __init__(self,
                 vocab_size: int,
                 embedding_dim: int = 128,
                 max_length: int = 100,
                 num_classes: int = 3,
                 lstm_units: int = 128,
                 dropout: float = 0.5,
                 recurrent_dropout: float = 0.2):
        
        
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.num_classes = num_classes
        
        # Build model using Functional API for better compatibility
        inputs = tf.keras.Input(shape=(max_length,))
        x = Embedding(vocab_size, embedding_dim)(inputs)
        x = Bidirectional(LSTM(lstm_units, dropout=dropout, recurrent_dropout=recurrent_dropout))(x)
        x = Dense(64, activation='relu')(x)
        x = Dropout(dropout)(x)
        outputs = Dense(num_classes, activation='softmax')(x)
        
        self.model = tf.keras.Model(inputs=inputs, outputs=outputs)
        
        self.model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def fit(self, 
            X_train: np.ndarray, 
            y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None,
            epochs: int = 10,
            batch_size: int = 32,
            verbose: int = 1):
        """Train the model."""
        
        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, y_val)
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose
        )
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        predictions = self.model.predict(X, verbose=0)
        return np.argmax(predictions, axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        return self.model.predict(X, verbose=0)
    
    def save(self, filepath: str):
        """Save model to file."""
        self.model.save(filepath)
    
    def load(self, filepath: str):
        """Load model from file."""
        self.model = tf.keras.models.load_model(filepath)
        return self


def prepare_sequences(texts: List[str], 
                     max_length: int = 100,
                     tokenizer=None) -> Tuple[np.ndarray, object, int]:
    """
    Prepare text sequences for deep learning models.
    
    Parameters:
    -----------
    texts : List[str]
        Input texts
    max_length : int
        Maximum sequence length
    tokenizer : Tokenizer, optional
        Keras tokenizer (if None, creates new one)
        
    Returns:
    --------
    tuple
        (padded_sequences, tokenizer, vocab_size)
    """
    # For TF 2.19+ compatibility, use direct tf.keras imports
    import re
    
    # Simple tokenizer implementation for TF 2.19 compatibility
    if tokenizer is None:
        # Create word vocabulary
        all_words = []
        for text in texts:
            # Basic tokenization
            words = re.findall(r'\b\w+\b', text.lower())
            all_words.extend(words)
        
        # Create word index
        unique_words = list(set(all_words))
        word_index = {word: i+1 for i, word in enumerate(unique_words)}
        
        # Create simple tokenizer object
        class SimpleTokenizer:
            def __init__(self, word_index):
                self.word_index = word_index
            
            def texts_to_sequences(self, texts):
                sequences = []
                for text in texts:
                    words = re.findall(r'\b\w+\b', text.lower())
                    sequence = [self.word_index.get(word, 0) for word in words]
                    sequences.append(sequence)
                return sequences
        
        tokenizer = SimpleTokenizer(word_index)
    
    # Convert texts to sequences
    sequences = tokenizer.texts_to_sequences(texts)
    
    # Pad sequences manually
    padded = []
    for seq in sequences:
        if len(seq) >= max_length:
            padded.append(seq[:max_length])
        else:
            padded.append(seq + [0] * (max_length - len(seq)))
    
    padded = np.array(padded)
    vocab_size = len(tokenizer.word_index) + 1
    
    return padded, tokenizer, vocab_size
