# Twitter Sentiment Analysis: Transformers vs Traditional ML

A comprehensive comparative study analyzing sentiment classification performance on real Twitter data using modern Transformer models versus traditional machine learning approaches.

## 📊 Dataset Overview

- **Source**: Twitter tweets related to Indian Prime Minister Narendra Modi
- **Size**: 162,981 tweets
- **Task**: Multi-class sentiment classification (Positive, Negative, Neutral)
- **Language**: Primarily English with some multilingual content
- **Domain**: Political discourse and public opinion

## 🤖 Models Implemented

### Transformer Models
- **BERT**: Bidirectional Encoder Representations from Transformers
- **RoBERTa**: Robustly Optimized BERT Pretraining Approach

### Traditional ML Models
- **SVM**: Support Vector Machine with RBF kernel
- **Naive Bayes**: Multinomial Naive Bayes classifier

## 🎯 Key Results

| Model | Accuracy | Processing Speed* | Memory Usage |
|-------|----------|------------------|--------------|
| BERT | 97.61% | ~50 tweets/sec | 4GB |
| RoBERTa | 94.19% | ~45 tweets/sec | 4GB |
| SVM | 85.47% | ~2,000 tweets/sec | 100MB |
| Naive Bayes | 74.25% | ~3,000 tweets/sec | 50MB |

*Processing speeds are approximate and depend on hardware configuration

## 🚀 Quick Start

### Prerequisites
```bash
pip install torch transformers scikit-learn pandas numpy matplotlib seaborn
```

### Basic Usage

#### Transformer Models
```python
from transformers import pipeline

# Load pre-trained sentiment analyzer
analyzer = pipeline("sentiment-analysis", 
                   model="nlptown/bert-base-multilingual-uncased-sentiment")

# Analyze sentiment
result = analyzer("Your tweet text here")
print(f"Sentiment: {result[0]['label']}, Confidence: {result[0]['score']:.3f}")
```

#### Traditional ML Models
```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB

# Preprocessing and vectorization
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X = vectorizer.fit_transform(preprocessed_tweets)

# Train models
svm_model = SVC(kernel='rbf', C=1.0)
nb_model = MultinomialNB(alpha=1.0)
```


## 🔍 Key Findings

### Performance Analysis
- **Accuracy Leadership**: Transformer models achieve 12-23 percentage points higher accuracy
- **Speed Trade-off**: Traditional ML processes text 40-60x faster
- **Complex Language Handling**: Transformers excel at sarcasm, negation, and context-dependent sentiment
- **Resource Requirements**: Transformers need GPU acceleration for practical deployment

### Real-World Applications
- **High-Accuracy Scenarios**: Use BERT/RoBERTa for brand monitoring, political analysis
- **Real-Time Processing**: Use SVM/Naive Bayes for live content filtering, customer service routing
- **Hybrid Approaches**: Combine both for optimal accuracy-speed balance

### Limitations

- Processing speeds depend heavily on hardware configuration
- Confidence distributions are model and dataset specific
- Cross-domain generalization requires additional validation

## Acknowledgments

- Dataset sourced from publicly available Twitter data
- Transformer models from Hugging Face Transformers library
- Traditional ML implementations using scikit-learn
- Visualization tools: matplotlib, seaborn