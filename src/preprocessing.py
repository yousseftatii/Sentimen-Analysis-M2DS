"""
Text preprocessing utilities for sentiment analysis.
Includes tokenization, stopwords removal, and stemming/lemmatization.
"""

import re
import string
import pandas as pd
import numpy as np
from typing import List, Optional
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4', quiet=True)


class TextPreprocessor:
    """
    Text preprocessing pipeline for sentiment analysis.
    
    Parameters:
    -----------
    lowercase : bool, default=True
        Convert text to lowercase
    remove_punctuation : bool, default=True
        Remove punctuation marks
    remove_stopwords : bool, default=True
        Remove common stopwords
    stemming : bool, default=False
        Apply Porter stemming
    lemmatization : bool, default=False
        Apply WordNet lemmatization
    remove_numbers : bool, default=False
        Remove numeric characters
    """
    
    def __init__(self, 
                 lowercase: bool = True,
                 remove_punctuation: bool = True,
                 remove_stopwords: bool = True,
                 stemming: bool = False,
                 lemmatization: bool = False,
                 remove_numbers: bool = False):
        
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_stopwords = remove_stopwords
        self.stemming = stemming
        self.lemmatization = lemmatization
        self.remove_numbers = remove_numbers
        
        # Initialize tools
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer() if stemming else None
        self.lemmatizer = WordNetLemmatizer() if lemmatization else None
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Parameters:
        -----------
        text : str
            Input text to clean
            
        Returns:
        --------
        str
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        if self.lowercase:
            text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove mentions and hashtags (social media specific)
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove numbers
        if self.remove_numbers:
            text = re.sub(r'\d+', '', text)
        
        # Remove punctuation
        if self.remove_punctuation:
            text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Remove extra whitespaces
        text = ' '.join(text.split())
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Parameters:
        -----------
        text : str
            Input text to tokenize
            
        Returns:
        --------
        List[str]
            List of tokens
        """
        try:
            tokens = word_tokenize(text)
        except:
            # Fallback to simple split if tokenization fails
            tokens = text.split()
        
        return tokens
    
    def remove_stop_words(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.
        
        Parameters:
        -----------
        tokens : List[str]
            List of tokens
            
        Returns:
        --------
        List[str]
            Filtered tokens
        """
        return [token for token in tokens if token not in self.stop_words]
    
    def apply_stemming(self, tokens: List[str]) -> List[str]:
        """
        Apply Porter stemming to tokens.
        
        Parameters:
        -----------
        tokens : List[str]
            List of tokens
            
        Returns:
        --------
        List[str]
            Stemmed tokens
        """
        return [self.stemmer.stem(token) for token in tokens]
    
    def apply_lemmatization(self, tokens: List[str]) -> List[str]:
        """
        Apply WordNet lemmatization to tokens.
        
        Parameters:
        -----------
        tokens : List[str]
            List of tokens
            
        Returns:
        --------
        List[str]
            Lemmatized tokens
        """
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess(self, text: str) -> str:
        """
        Apply full preprocessing pipeline.
        
        Parameters:
        -----------
        text : str
            Input text
            
        Returns:
        --------
        str
            Preprocessed text
        """
        # Clean text
        text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(text)
        
        # Remove stopwords
        if self.remove_stopwords:
            tokens = self.remove_stop_words(tokens)
        
        # Apply stemming
        if self.stemming and self.stemmer:
            tokens = self.apply_stemming(tokens)
        
        # Apply lemmatization
        if self.lemmatization and self.lemmatizer:
            tokens = self.apply_lemmatization(tokens)
        
        # Join tokens back into string
        return ' '.join(tokens)
    
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """
        Preprocess a batch of texts.
        
        Parameters:
        -----------
        texts : List[str]
            List of input texts
            
        Returns:
        --------
        List[str]
            List of preprocessed texts
        """
        return [self.preprocess(text) for text in texts]


def load_data(filepath: str, text_column: str = None, label_column: str = None) -> pd.DataFrame:
    """
    Load sentiment analysis dataset.
    
    Parameters:
    -----------
    filepath : str
        Path to CSV file
    text_column : str, optional
        Name of the text column (if None, uses first column)
    label_column : str, optional
        Name of the label column (if None, uses second column)
        
    Returns:
    --------
    pd.DataFrame
        Loaded dataset
    """
    df = pd.read_csv(filepath)    
    return df


def encode_labels(df: pd.DataFrame, label_column: str = 'sentiment') -> tuple:
    """
    Encode sentiment labels to numeric values.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    label_column : str
        Name of the label column
        
    Returns:
    --------
    tuple
        (dataframe with encoded labels, label mapping dictionary)
    """
    # Create label mapping
    unique_labels = df[label_column].unique()
    label_map = {label: idx for idx, label in enumerate(sorted(unique_labels))}
    
    # Create reverse mapping
    reverse_map = {idx: label for label, idx in label_map.items()}
    
    # Encode labels
    df['label_encoded'] = df[label_column].map(label_map)
    
    return df, label_map, reverse_map


def prepare_dataset(filepath: str, 
                   preprocessor: Optional[TextPreprocessor] = None,
                   test_size: float = 0.2,
                   random_state: int = 42) -> dict:
    """
    Load and prepare dataset for training.
    
    Parameters:
    -----------
    filepath : str
        Path to dataset CSV file
    preprocessor : TextPreprocessor, optional
        Preprocessor instance (if None, creates default)
    test_size : float
        Proportion of test data
    random_state : int
        Random seed for reproducibility
        
    Returns:
    --------
    dict
        Dictionary containing processed data and metadata
    """
    from sklearn.model_selection import train_test_split
    
    # Load data
    df = load_data(filepath)
    
    # Remove any null values
    df = df.dropna()
    
    # Remove duplicates
    df = df.drop_duplicates()
    
    # Encode labels
    df, label_map, reverse_map = encode_labels(df)
    
    # Initialize preprocessor if not provided
    if preprocessor is None:
        preprocessor = TextPreprocessor()
    
    # Preprocess texts
    print("Preprocessing texts...")
    df['text_processed'] = preprocessor.preprocess_batch(df['text'].tolist())
    
    # Split data
    # Check if stratification is possible (need at least 2 samples per class)
    class_counts = df['label_encoded'].value_counts()
    min_class_count = class_counts.min()
    
    if min_class_count >= 2 and min_class_count >= test_size * len(df):
        # Safe to use stratification
        stratify = df['label_encoded']
    else:
        # Not safe to stratify, use random split
        stratify = None
        print(f"Warning: Minimum class count is {min_class_count}. Using random split instead of stratified split.")
    
    X_train, X_test, y_train, y_test = train_test_split(
        df['text_processed'],
        df['label_encoded'],
        test_size=test_size,
        random_state=random_state,
        stratify=stratify
    )
    
    return {
        'X_train': X_train.values,
        'X_test': X_test.values,
        'y_train': y_train.values,
        'y_test': y_test.values,
        'label_map': label_map,
        'reverse_map': reverse_map,
        'df': df,
        'preprocessor': preprocessor
    }
