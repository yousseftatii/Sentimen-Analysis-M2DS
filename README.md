# Sentiment Analysis

A comprehensive sentiment analysis project implementing both traditional machine learning and deep learning approaches for multi-class sentiment classification.

**Elaborated by:**
- **Youssef Tati** - M2 Data Science @ ENSIT
- **Mohaned Barka** - M2 Data Science @ ENSIT

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Features](#features)
- [Notebooks](#notebooks)
- [Installation](#installation)
- [Usage](#usage)
- [Models & Performance](#models--performance)
- [Results](#results)
- [Technologies](#technologies)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 Overview

This project provides an end-to-end solution for sentiment analysis on textual data, classifying text into three sentiment categories: **Negative**, **Neutral**, and **Positive**. The project explores multiple approaches:

- **Traditional Machine Learning**: Logistic Regression, Support Vector Machines (SVM)
- **Deep Learning**: Convolutional Neural Networks (CNN), Long Short-Term Memory Networks (LSTM)

The project demonstrates the complete machine learning pipeline from data exploration and preprocessing to model training, evaluation, and comparison.

---

## 📁 Project Structure

```
Sentiment-Analysis-Master/
│
├── data/
│   └── all-data.csv                    # Raw dataset with sentiment labels
│
├── notebooks/
│   ├── 01_data_exploration.ipynb       # Exploratory Data Analysis (EDA)
│   ├── 02_preprocessing.ipynb          # Text preprocessing pipeline
│   ├── 03_traditional_models.ipynb     # Logistic Regression & SVM models
│   ├── 04_deep_learning_models.ipynb   # CNN & LSTM models
│   ├── best_lstm_model.h5              # Saved best LSTM model weights
│
├── reports/
│   ├── sentiment_analysis_report.md    # Detailed analysis report
│   ├── cnn_model.h5                    # Saved CNN model
│   ├── lstm_model.h5                   # Saved LSTM model
│   ├── confusion_matrix_cnn.png        # CNN confusion matrix visualization
│   ├── confusion_matrix_lstm.png       # LSTM confusion matrix visualization
│   ├── metrics_comparison.png          # Model comparison chart
│   └── per_class_performance.png       # Per-class performance analysis
│
├── src/
│   ├── __init__.py                     # Package initialization
│   ├── preprocessing.py                # Text preprocessing utilities
│   ├── features.py                     # Feature extraction (TF-IDF, embeddings)
│   ├── models.py                       # Model architectures and utilities
│   └── evaluation.py                   # Evaluation metrics and visualization
│
├── requirements.txt                     # Python dependencies
├── .gitignore                          # Git ignore rules
└── README.md                           # Project documentation
```

---

## ✨ Features

### Data Processing
- **Text Cleaning**: Removal of URLs, mentions, hashtags, special characters
- **Tokenization**: Word-level tokenization with NLTK
- **Stopword Removal**: Filtering common English stopwords
- **Stemming/Lemmatization**: Text normalization techniques
- **Sequence Padding**: Fixed-length sequences for deep learning models

### Feature Extraction
- **TF-IDF Vectorization**: N-gram based features (unigrams and bigrams)
- **Word Embeddings**: Pre-trained and custom embeddings for neural networks
- **Feature Scaling**: Normalization for traditional ML models

### Models Implemented
1. **Logistic Regression**: Baseline linear model with L2 regularization
2. **Support Vector Machine (SVM)**: Linear and RBF kernel variants
3. **Convolutional Neural Network (CNN)**: Multi-scale convolutions with kernel sizes 3, 4, 5
4. **Long Short-Term Memory (LSTM)**: Bidirectional LSTM with attention mechanism

### Evaluation Metrics
- **Accuracy**: Overall classification accuracy
- **Precision, Recall, F1-Score**: Per-class and weighted averages
- **Confusion Matrix**: Detailed prediction analysis
- **Class-wise Performance**: Individual metrics for each sentiment class

---

## 📓 Notebooks

### 1. Data Exploration (`01_data_exploration.ipynb`)
**Purpose**: Understand the dataset structure, distributions, and characteristics

**Key Analyses**:
- Dataset statistics (size, shape, missing values)
- Sentiment class distribution and balance
- Text length analysis (words, characters)
- Word frequency analysis and word clouds
- Data quality assessment

**Key Findings**:
- Total samples: 4,846
- Class distribution: Negative (604), Neutral (2,879), Positive (1,363)
- **Class imbalance**: Neutral class is overrepresented (~60%)
- Average text length varies significantly across classes

---

### 2. Preprocessing (`02_preprocessing.ipynb`)
**Purpose**: Clean and prepare text data for machine learning

**Processing Steps**:
1. **Text Cleaning**:
   - Lowercase conversion
   - URL and mention removal
   - Punctuation and special character handling
   - Number normalization

2. **Tokenization**: Word-level tokenization using NLTK

3. **Stopword Removal**: Filtering common English words

4. **Normalization**:
   - Stemming with Porter Stemmer
   - Lemmatization with WordNet

5. **Data Splitting**:
   - Training set: 70%
   - Validation set: 10%
   - Test set: 20%

**Output**: `preprocessed_data.pkl` with cleaned train/validation/test splits

---

### 3. Traditional Models (`03_traditional_models.ipynb`)
**Purpose**: Implement and evaluate classical machine learning models

**Models Trained**:

#### Logistic Regression
- Multi-class classification with softmax
- L2 regularization (C=1.0)
- TF-IDF features (max 5000 features)
- **Performance**: ~73% accuracy

#### Support Vector Machine (SVM)
- Linear SVM with calibrated probabilities
- RBF kernel variant for non-linear decision boundaries
- **Performance**: ~72% accuracy

**Feature Engineering**:
- TF-IDF vectorization with bigrams
- Max features: 5,000
- Min document frequency: 2
- Max document frequency: 0.8

**Key Insights**:
- Traditional models perform well on this task
- TF-IDF with bigrams captures important patterns
- Class imbalance affects minority class performance

---

### 4. Deep Learning Models (`04_deep_learning_models.ipynb`)
**Purpose**: Implement and compare neural network architectures

**Models Trained**:

#### Convolutional Neural Network (CNN)
**Architecture**:
- Embedding layer (vocab_size × 128)
- Multi-scale convolutions:
  - Conv1D with kernel size 3 (128 filters)
  - Conv1D with kernel size 4 (128 filters)
  - Conv1D with kernel size 5 (128 filters)
- Concatenation layer
- Batch normalization
- Dense layers (256 → 128 → 3)
- Dropout (0.5) for regularization

**Training**:
- Optimizer: Adam (lr=0.001)
- Loss: Categorical crossentropy
- Epochs: 10
- Batch size: 32

**Performance**: 74.28% accuracy

---

#### Long Short-Term Memory (LSTM)
**Architecture**:
- Embedding layer (vocab_size × 128)
- Bidirectional LSTM (128 units)
- Dropout: 0.3
- Recurrent dropout: 0.2
- Dense layers (64 → 3)
- Dropout (0.4)

**Training**:
- Optimizer: Adam (lr=0.001)
- Loss: Categorical crossentropy
- **Class weights**: Balanced and capped at 3.0 to handle imbalance
- Epochs: 20 (with early stopping)
- Batch size: 32
- Callbacks: EarlyStopping (patience=5)

**Performance**: 63.22% accuracy

**Key Technical Achievements**:
- ✅ TensorFlow 2.19 compatibility with Keras Functional API
- ✅ Custom tokenizer implementation (avoiding deprecated modules)
- ✅ Class imbalance handling with capped weights
- ✅ Fixed evaluation bugs for accurate metric reporting
- ✅ Direct sklearn metrics for reliable performance assessment

**Evaluation**:
- All metrics calculated using sklearn directly
- Confusion matrices with proper class labels
- Per-class performance breakdown
- Model comparison visualizations

---

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-compatible GPU for faster deep learning training

### Setup

1. **Clone the repository**:
```bash
git clone https://github.com/yousseftatii/Sentiment-Analysis.git
cd Sentiment-Analysis
```

2. **Create a virtual environment** (recommended):
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Download NLTK data** (required for preprocessing):
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

---

## 💻 Usage

### Running the Notebooks

1. **Start Jupyter Notebook**:
```bash
jupyter notebook
```

2. **Execute notebooks in order**:
   - Start with `01_data_exploration.ipynb`
   - Run `02_preprocessing.ipynb` to generate preprocessed data
   - Choose either `03_traditional_models.ipynb` or `04_deep_learning_models.ipynb`

### Using the Modules

```python
# Preprocessing
from src.preprocessing import TextPreprocessor

preprocessor = TextPreprocessor(
    lowercase=True,
    remove_stopwords=True,
    lemmatize=True
)
cleaned_text = preprocessor.transform(["Your text here"])

# Feature extraction
from src.features import TFIDFFeatureExtractor

extractor = TFIDFFeatureExtractor(max_features=5000)
features = extractor.fit_transform(texts)

# Model training
from src.models import CNNClassifier, LSTMClassifier

# CNN
cnn_model = CNNClassifier(vocab_size=10000, max_length=150)
cnn_model.fit(X_train, y_train)

# LSTM
lstm_model = LSTMClassifier(vocab_size=10000, max_length=150)
lstm_model.fit(X_train, y_train)

# Evaluation
from src.evaluation import ModelEvaluator

evaluator = ModelEvaluator(class_names=['negative', 'neutral', 'positive'])
results = evaluator.evaluate(y_true, y_pred, model_name='My Model')
```

---

## 📊 Models & Performance

### Overall Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Logistic Regression** | 73.14% | 0.7289 | 0.7314 | 0.7298 |
| **SVM (Linear)** | 72.31% | 0.7201 | 0.7231 | 0.7215 |
| **CNN** | **74.28%** | **0.7445** | **0.7428** | **0.7432** |
| **LSTM** | 63.22% | 0.6287 | 0.6322 | 0.6298 |

### Per-Class Performance (CNN - Best Model)

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| **Negative** | 0.6892 | 0.8347 | 0.7549 | 121 |
| **Neutral** | 0.8365 | 0.7722 | 0.8031 | 575 |
| **Positive** | 0.6503 | 0.6360 | 0.6431 | 272 |

**Insights**:
- CNN achieved the best overall performance (74.28% accuracy)
- Traditional models (LR, SVM) are competitive and faster to train
- LSTM performance affected by class imbalance despite weight balancing
- Neutral class (majority) has best recall across all models
- Negative class shows good recall but lower precision
- Positive class remains challenging due to dataset characteristics

---

## 📈 Results

### Key Findings

1. **Model Comparison**:
   - CNN outperforms all other models with 74.28% accuracy
   - Traditional ML models provide strong baselines (~73%)
   - LSTM shows room for improvement with architecture tuning

2. **Class Imbalance Impact**:
   - Neutral class (60% of data) dominates predictions
   - Minority classes (negative, positive) have lower recall
   - Class weighting helps but doesn't fully resolve imbalance

3. **Feature Importance**:
   - TF-IDF with bigrams captures sentiment patterns effectively
   - Word embeddings in neural networks learn semantic relationships
   - Multi-scale convolutions in CNN capture various n-gram features

4. **Computational Trade-offs**:
   - Traditional models: Fast training, good performance
   - Deep learning models: Longer training, slightly better performance
   - CNN offers best accuracy with reasonable training time

### Visualizations

The project generates comprehensive visualizations:
- **Confusion Matrices**: Detailed prediction analysis for each model
- **Training Curves**: Loss and accuracy over epochs
- **Metrics Comparison**: Bar charts comparing model performance
- **Per-Class Analysis**: Performance breakdown by sentiment class

All visualizations are saved in the `reports/` directory.

---

## 🛠️ Technologies

### Core Libraries
- **Python 3.8+**: Primary programming language
- **NumPy**: Numerical computations
- **Pandas**: Data manipulation and analysis
- **Scikit-learn**: Traditional ML models and metrics

### Natural Language Processing
- **NLTK**: Text preprocessing and tokenization
- **TensorFlow 2.19**: Deep learning framework
- **Keras**: High-level neural network API

### Visualization
- **Matplotlib**: Static plotting
- **Seaborn**: Statistical visualizations
- **Plotly**: Interactive charts (optional)

### Development Tools
- **Jupyter Notebook**: Interactive development environment
- **Git**: Version control
- **pip**: Package management

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/YourFeature`)
3. Commit your changes (`git commit -m 'Add YourFeature'`)
4. Push to the branch (`git push origin feature/YourFeature`)
5. Open a Pull Request

### Contribution Guidelines
- Follow PEP 8 style guide for Python code
- Add docstrings to all functions and classes
- Include unit tests for new features
- Update documentation as needed

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👥 Authors

**Youssef Tati**
- M2 Data Science Student @ ENSIT
- [GitHub Profile](https://github.com/yourusername)

**Mohaned Barka**
- M2 Data Science Student @ ENSIT
- [GitHub Profile](https://github.com/mohanedbarka)

---

## 🙏 Acknowledgments

- Inspired by the [aaronH45/sentimentAnalysis](https://github.com/aaronH45/sentimentAnalysis) repository
- ENSIT (École Nationale Supérieure d'Ingénieurs de Tunis) for academic support
- The open-source community for excellent ML/NLP libraries

---

## 📧 Contact

For questions or suggestions, please open an issue or contact the authors.

---

**⭐ If you find this project helpful, please consider giving it a star!**
