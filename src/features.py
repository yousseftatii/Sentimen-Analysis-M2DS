"""
Feature extraction utilities for sentiment analysis.
Includes TF-IDF, word embeddings, and BERT representations.
"""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle


class TFIDFFeatureExtractor:
    """
    TF-IDF feature extraction for text data.
    
    Parameters:
    -----------
    max_features : int, default=5000
        Maximum number of features
    min_df : int or float, default=2
        Minimum document frequency
    max_df : float, default=0.8
        Maximum document frequency
    ngram_range : tuple, default=(1, 2)
        N-gram range for feature extraction
    """
    
    def __init__(self, 
                 max_features: int = 5000,
                 min_df: int = 2,
                 max_df: float = 0.8,
                 ngram_range: Tuple[int, int] = (1, 2)):
        
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range
        )
    
    def fit(self, texts: List[str]):
        """
        Fit the TF-IDF vectorizer on training texts.
        
        Parameters:
        -----------
        texts : List[str]
            Training texts
        """
        self.vectorizer.fit(texts)
        return self
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts to TF-IDF features.
        
        Parameters:
        -----------
        texts : List[str]
            Input texts
            
        Returns:
        --------
        np.ndarray
            TF-IDF feature matrix
        """
        return self.vectorizer.transform(texts).toarray()
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        Fit vectorizer and transform texts.
        
        Parameters:
        -----------
        texts : List[str]
            Training texts
            
        Returns:
        --------
        np.ndarray
            TF-IDF feature matrix
        """
        return self.vectorizer.fit_transform(texts).toarray()
    
    def get_feature_names(self) -> List[str]:
        """Get feature names from vectorizer."""
        return self.vectorizer.get_feature_names_out().tolist()
    
    def save(self, filepath: str):
        """Save vectorizer to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self.vectorizer, f)
    
    def load(self, filepath: str):
        """Load vectorizer from file."""
        with open(filepath, 'rb') as f:
            self.vectorizer = pickle.load(f)
        return self


class Word2VecFeatureExtractor:
    """
    Word2Vec feature extraction using Gensim.
    
    Parameters:
    -----------
    vector_size : int, default=100
        Dimensionality of word vectors
    window : int, default=5
        Context window size
    min_count : int, default=2
        Minimum word frequency
    workers : int, default=4
        Number of worker threads
    """
    
    def __init__(self, 
                 vector_size: int = 100,
                 window: int = 5,
                 min_count: int = 2,
                 workers: int = 4):
        
        from gensim.models import Word2Vec
        
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.model = None
    
    def fit(self, texts: List[str]):
        """
        Train Word2Vec model.
        
        Parameters:
        -----------
        texts : List[str]
            Training texts (preprocessed)
        """
        from gensim.models import Word2Vec
        
        # Tokenize texts
        sentences = [text.split() for text in texts]
        
        # Train model
        self.model = Word2Vec(
            sentences=sentences,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers
        )
        
        return self
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts to averaged word vectors.
        
        Parameters:
        -----------
        texts : List[str]
            Input texts
            
        Returns:
        --------
        np.ndarray
            Document vectors (average of word vectors)
        """
        vectors = []
        
        for text in texts:
            words = text.split()
            word_vectors = []
            
            for word in words:
                if word in self.model.wv:
                    word_vectors.append(self.model.wv[word])
            
            if word_vectors:
                # Average word vectors
                doc_vector = np.mean(word_vectors, axis=0)
            else:
                # Zero vector if no words found
                doc_vector = np.zeros(self.vector_size)
            
            vectors.append(doc_vector)
        
        return np.array(vectors)
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        Fit model and transform texts.
        
        Parameters:
        -----------
        texts : List[str]
            Training texts
            
        Returns:
        --------
        np.ndarray
            Document vectors
        """
        self.fit(texts)
        return self.transform(texts)
    
    def save(self, filepath: str):
        """Save model to file."""
        if self.model:
            self.model.save(filepath)
    
    def load(self, filepath: str):
        """Load model from file."""
        from gensim.models import Word2Vec
        self.model = Word2Vec.load(filepath)
        return self


class BERTFeatureExtractor:
    """
    BERT feature extraction using transformers library.
    
    Parameters:
    -----------
    model_name : str, default='bert-base-uncased'
        Pre-trained BERT model name
    max_length : int, default=128
        Maximum sequence length
    batch_size : int, default=32
        Batch size for encoding
    """
    
    def __init__(self, 
                 model_name: str = 'bert-base-uncased',
                 max_length: int = 128,
                 batch_size: int = 32):
        
        from transformers import BertTokenizer, BertModel
        import torch
        
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        
        # Load tokenizer and model
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts to BERT embeddings.
        
        Parameters:
        -----------
        texts : List[str]
            Input texts
            
        Returns:
        --------
        np.ndarray
            BERT embeddings (CLS token representations)
        """
        import torch
        
        embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            
            # Tokenize
            encoded = self.tokenizer.batch_encode_plus(
                batch_texts,
                add_special_tokens=True,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_attention_mask=True,
                return_tensors='pt'
            )
            
            input_ids = encoded['input_ids'].to(self.device)
            attention_mask = encoded['attention_mask'].to(self.device)
            
            # Get BERT embeddings
            with torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                # Use CLS token representation
                cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                embeddings.append(cls_embeddings)
        
        return np.vstack(embeddings)
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts (no fitting needed for pre-trained BERT).
        
        Parameters:
        -----------
        texts : List[str]
            Input texts
            
        Returns:
        --------
        np.ndarray
            BERT embeddings
        """
        return self.transform(texts)


def prepare_features(X_train: List[str], 
                    X_test: List[str],
                    method: str = 'tfidf',
                    **kwargs) -> Tuple[np.ndarray, np.ndarray, object]:
    """
    Prepare features using specified method.
    
    Parameters:
    -----------
    X_train : List[str]
        Training texts
    X_test : List[str]
        Test texts
    method : str
        Feature extraction method ('tfidf', 'word2vec', 'bert')
    **kwargs
        Additional arguments for feature extractor
        
    Returns:
    --------
    tuple
        (train_features, test_features, extractor)
    """
    
    if method == 'tfidf':
        extractor = TFIDFFeatureExtractor(**kwargs)
        X_train_features = extractor.fit_transform(X_train)
        X_test_features = extractor.transform(X_test)
    
    elif method == 'word2vec':
        extractor = Word2VecFeatureExtractor(**kwargs)
        X_train_features = extractor.fit_transform(X_train)
        X_test_features = extractor.transform(X_test)
    
    elif method == 'bert':
        extractor = BERTFeatureExtractor(**kwargs)
        X_train_features = extractor.transform(X_train)
        X_test_features = extractor.transform(X_test)
    
    else:
        raise ValueError(f"Unknown feature extraction method: {method}")
    
    return X_train_features, X_test_features, extractor
