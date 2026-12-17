------       +  # Comprehensive Roadmap: Mastering RAG Retrieval Systems
## From Fundamentals to Production Expertise

---

## Table of Contents
1. [Introduction & Prerequisites](#introduction--prerequisites)
2. [Phase 1: Foundations (Weeks 1-3)](#phase-1-foundations-weeks-1-3)
3. [Phase 2: Core Retrieval Methods (Weeks 4-7)](#phase-2-core-retrieval-methods-weeks-4-7)
4. [Phase 3: Advanced Retrieval Techniques (Weeks 8-11)](#phase-3-advanced-retrieval-techniques-weeks-8-11)
5. [Phase 4: Production & Optimization (Weeks 12-16)](#phase-4-production--optimization-weeks-12-16)
6. [Phase 5: Specialization (Weeks 17-20)](#phase-5-specialization-weeks-17-20)
7. [Interview Preparation](#interview-preparation)
8. [Resource Index](#resource-index)

---

## Introduction & Prerequisites

### What This Roadmap Covers
This roadmap focuses exclusively on the **retrieval component** of RAG systems, diving deep into:
- How to find the most relevant documents for a query
- Different search paradigms (sparse, dense, hybrid)
- Ranking and reranking strategies
- Evaluation and optimization techniques
- Production-level implementations

### Assumed Knowledge
✓ Fundamentals of LLMs and transformers  
✓ Basic understanding of RAG architecture  
✓ Python programming proficiency  
✓ Linear algebra basics (vectors, dot products, matrices)  
✓ Basic probability and statistics  

### Learning Methodology
- **Theory First**: Understand the "why" before implementation
- **Mathematical Intuition**: Know the math behind each technique
- **Hands-on Projects**: Build working systems after each phase
- **Real-world Context**: Learn when and why to use each method
- **Production Focus**: Aim for scalable, maintainable code

---

# PHASE 1: FOUNDATIONS (Weeks 1-3)

## Week 1: Information Retrieval Fundamentals

### 1.1 Core Concepts: Information Retrieval (IR) Basics

**What You'll Learn:**
- Definition of IR and its relation to RAG
- Document representation methods
- Query understanding
- Relevance scoring
- Ranking principles

**Mathematical Intuition:**
```
Retrieval System: Query → Representation → Scoring → Ranking → Results

Relevance Score = f(Query_representation, Document_representation)

The goal: Maximize relevance of top-K results
```

**Prerequisites:**
- Basic Python
- Linear algebra (vectors, matrix operations)

**Learning Resources:**
1. **"Introduction to Information Retrieval" (IIR)** - Manning, Raghavan, Schütze
   - Chapter 1: Boolean retrieval
   - Chapter 6: Scoring, term weighting, and the vector space model
   - Free online: https://nlp.stanford.edu/IR-book/

2. **Stanford CS276: Information Retrieval and Web Search** - Chris Manning
   - Lecture 1-3: IR Fundamentals
   - YouTube playlist available
   - Covers retrieval principles and document representation

3. **Blog: "What is Information Retrieval?"** - Hugging Face
   - https://huggingface.co/blog/what-is-retrieval
   - Clear overview of IR in NLP context

**Key Concepts to Understand:**
- Document collections and indexing
- Query formulation
- Ranking functions
- Recall vs Precision tradeoff
- The vector space model

**Hands-on Exercise:**
```python
# Exercise 1.1: Implement a simple term-frequency document representation
# Task: Create a basic search system using raw term frequencies

def create_tf_matrix(documents):
    """
    Create term-frequency matrix for documents
    Input: List of documents (strings)
    Output: TF matrix and vocabulary
    """
    # Count term occurrences in each document
    # Create sparse matrix representation
    # Return matrix and vocabulary mapping
    pass

def simple_search(query, tf_matrix, vocab):
    """
    Basic search using dot product
    """
    pass

# Test with sample documents
documents = [
    "machine learning and artificial intelligence",
    "deep learning neural networks",
    "natural language processing with transformers"
]
results = simple_search("machine learning", tf_matrix, vocab)
```

---

### 1.2 Text Representation Techniques

**What You'll Learn:**
- Bag-of-Words (BoW) representation
- TF (Term Frequency)
- IDF (Inverse Document Frequency)
- Normalization and smoothing

**Mathematical Concepts:**

```
TF (Term Frequency):
TF(t, d) = frequency of term t in document d

IDF (Inverse Document Frequency):
IDF(t) = log(N / df(t))
where N = total documents, df(t) = documents containing term t

Normalized TF-IDF:
TF-IDF(t, d) = TF(t, d) × IDF(t) / ||document vector||
```

**Learning Resources:**
1. **Scikit-learn Documentation: TfidfVectorizer**
   - https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
   - Includes clear mathematical explanations

2. **"The Anatomy of a Search Engine"** - Page, Brin, et al.
   - Foundational paper on term weighting
   - https://infolab.stanford.edu/~backrub/google.html

**Hands-on Exercise:**
```python
# Exercise 1.2: Build TF-IDF representation
from sklearn.feature_extraction.text import TfidfVectorizer

documents = [
    "information retrieval is about finding relevant documents",
    "machine learning requires data and algorithms",
    "vector representations capture semantic meaning"
]

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(max_features=100)
tfidf_matrix = vectorizer.fit_transform(documents)

# Task: Implement cosine similarity search
def cosine_search(query, tfidf_matrix, vectorizer):
    """Find most similar documents using cosine similarity"""
    pass

# Test your implementation
query = "retrieval and documents"
results = cosine_search(query, tfidf_matrix, vectorizer)
print(f"Top results for '{query}': {results}")
```

---

### 1.3 Similarity Metrics Fundamentals

**What You'll Learn:**
- Cosine Similarity
- Euclidean Distance
- Manhattan Distance
- Dot Product (inner product)
- When to use each metric

**Mathematical Intuition:**

```
COSINE SIMILARITY:
cos(θ) = (A · B) / (||A|| × ||B||)
Range: [-1, 1] (1 = identical direction, 0 = orthogonal)
Use: When only direction matters, not magnitude

EUCLIDEAN DISTANCE:
d = √(Σ(x_i - y_i)²)
Range: [0, ∞) (0 = identical)
Use: Geometric distance in space

MANHATTAN DISTANCE:
d = Σ|x_i - y_i|
Range: [0, ∞)
Use: Grid-based distance

DOT PRODUCT:
A · B = Σ(a_i × b_i)
Range: [-∞, ∞] (depends on magnitude)
Use: Efficiency, normalized vectors
```

**Visualization Concepts:**
- Cosine similarity measures angle between vectors
- Euclidean measures actual distance
- With normalized vectors, cosine ≈ inner product

**Learning Resources:**
1. **"Distance Metrics in Machine Learning"** - Intro to ML blog series
   - Clear visual explanations
   - https://www.saedsayad.com/distance_metrics.htm

2. **3Blue1Brown: "Dot products and duality"**
   - YouTube: Brilliant geometric intuition
   - Makes dot products truly understandable

**Hands-on Exercise:**
```python
# Exercise 1.3: Implement and compare similarity metrics

import numpy as np

def cosine_similarity(a, b):
    """Compute cosine similarity between vectors a and b"""
    # a · b / (||a|| × ||b||)
    pass

def euclidean_distance(a, b):
    """Compute Euclidean distance"""
    pass

def manhattan_distance(a, b):
    """Compute Manhattan distance"""
    pass

def dot_product(a, b):
    """Compute dot product"""
    pass

# Test vectors
vec1 = np.array([1, 0, 0])
vec2 = np.array([1, 1, 0])
vec3 = np.array([0, 1, 0])

# Task: Compute all similarity metrics for these vectors
# Task: Explain the differences in results
# Task: Create a visualization showing these relationships

# Bonus: Test with normalized vs unnormalized vectors
# How do results change?
```

---

## Week 2: Sparse Retrieval Methods

### 2.1 Keyword Search and BM25

**What You'll Learn:**
- Boolean retrieval model
- Term matching and indexing
- BM25 (Best Matching 25) algorithm
- Why BM25 is the industry standard
- Practical BM25 implementation

**Mathematical Background:**

```
BM25 FORMULA:
score(D, Q) = Σ IDF(q_i) × (f(q_i, D) × (k1 + 1)) / 
              (f(q_i, D) + k1 × (1 - b + b × (|D| / avgdl)))

Where:
- Q = query terms
- D = document
- f(q_i, D) = frequency of term q_i in D
- |D| = document length
- avgdl = average document length
- k1, b = hyperparameters (typically k1=1.5, b=0.75)
- IDF(q_i) = log((N - df(q_i) + 0.5) / (df(q_i) + 0.5) + 1)

Key Insights:
- Saturates term frequency (diminishing returns)
- Normalizes for document length
- More empirical than TF-IDF
- Proven effective across domains
```

**Why BM25 is Still Relevant:**
- Interpretable: relies on term matching, not learned weights
- Robust: works with minimal training data
- Efficient: inverted index lookups
- Stable: doesn't overfit to specific datasets
- Proven: decades of successful deployments

**Learning Resources:**
1. **"Okapi BM25"** - Explanation and history
   - https://en.wikipedia.org/wiki/Okapi_BM25
   - Academic paper: Robertson et al., 2009

2. **Elasticsearch Documentation: BM25 Scoring**
   - https://www.elastic.co/guide/en/elasticsearch/reference/current/index-modules-similarity.html
   - Practical implementation details

3. **Lucene Documentation: TFIDFSimilarity**
   - Shows how search engines implement BM25

4. **Blog: "Understanding BM25"** - Elastic
   - https://www.elastic.co/blog/found-fuzzy-search
   - Clear explanations with examples

**Hands-on Exercise:**
```python
# Exercise 2.1: Implement BM25 from scratch

from collections import defaultdict
import math

class BM25:
    """Implement BM25 retrieval algorithm"""
    
    def __init__(self, documents, k1=1.5, b=0.75):
        """
        Initialize BM25
        
        Args:
            documents: List of document strings
            k1: Term saturation parameter
            b: Length normalization parameter
        """
        self.k1 = k1
        self.b = b
        self.documents = documents
        
        # Build inverted index
        self.inverted_index = defaultdict(list)
        self.doc_freqs = defaultdict(int)
        self.doc_lengths = []
        self.avg_doc_length = 0
        
        # Implement indexing
        pass
    
    def compute_idf(self, term):
        """Compute IDF for a term"""
        # IDF formula
        pass
    
    def score_document(self, query, doc_idx):
        """Score a document for a query"""
        # BM25 scoring formula
        pass
    
    def retrieve(self, query, top_k=10):
        """Retrieve top-k documents for query"""
        # Score all documents and return top-k
        pass

# Test implementation
documents = [
    "information retrieval is the task of finding relevant documents",
    "machine learning models learn from data",
    "information extraction from unstructured text",
    "document ranking and relevance scoring"
]

bm25 = BM25(documents)
results = bm25.retrieve("information retrieval", top_k=3)

# Task: Compare your results with a library implementation
# Install: pip install rank-bm25
# from rank_bm25 import BM25Okapi
```

---

### 2.2 Inverted Indexes and Indexing

**What You'll Learn:**
- Inverted index data structure
- Creating and maintaining indexes
- Query processing with inverted indexes
- Index compression and optimization
- Trade-offs in index design

**Core Concept:**

```
Standard Index (Forward Index):
Document 1 → [term1, term2, term3, ...]
Document 2 → [term1, term4, ...]

Inverted Index:
term1 → [Document 1, Document 2, ...]
term2 → [Document 1, ...]
term3 → [Document 1, ...]
term4 → [Document 2, ...]

Benefits:
- Fast term-based lookups
- Natural for keyword search
- Efficient for boolean queries
```

**Learning Resources:**
1. **IIR Book: Chapter 4 - Index Construction**
   - https://nlp.stanford.edu/IR-book/
   - Covers scalable indexing

2. **Lucene Documentation: How Lucene Works**
   - https://lucene.apache.org/
   - Real-world index implementation

3. **"An Introduction to Search" - Moz**
   - https://moz.com/beginners-guide-to-seo
   - Section on how search engines index

**Hands-on Exercise:**
```python
# Exercise 2.2: Build an inverted index

from collections import defaultdict
import json

class InvertedIndex:
    """Build and query an inverted index"""
    
    def __init__(self):
        self.index = defaultdict(list)
        self.documents = {}
        self.postings = defaultdict(list)  # postings list with positions
    
    def add_document(self, doc_id, text):
        """Add document to index"""
        self.documents[doc_id] = text
        tokens = self.tokenize(text)
        
        for position, token in enumerate(tokens):
            self.postings[token].append({
                'doc_id': doc_id,
                'position': position,
                'term_freq': tokens.count(token)
            })
    
    def tokenize(self, text):
        """Simple tokenization"""
        return text.lower().split()
    
    def query(self, query_terms):
        """Retrieve documents containing all query terms (AND query)"""
        if not query_terms:
            return []
        
        # Get documents for first term
        candidate_docs = set(
            [p['doc_id'] for p in self.postings[query_terms[0]]]
        )
        
        # Intersect with other terms
        for term in query_terms[1:]:
            docs_with_term = set(
                [p['doc_id'] for p in self.postings[term]]
            )
            candidate_docs &= docs_with_term
        
        return sorted(list(candidate_docs))

# Build and test
index = InvertedIndex()
documents = [
    (1, "cat sat on the mat"),
    (2, "the dog played in the park"),
    (3, "cat and dog are pets"),
]

for doc_id, text in documents:
    index.add_document(doc_id, text)

# Test queries
results = index.query(['cat', 'sat'])  # Should return [1]
results = index.query(['cat', 'dog'])  # Should return [3]

# Task: Implement phrase queries ("cat sat")
# Task: Implement OR queries
# Task: Implement NOT queries
```

---

## Week 3: Introduction to Dense Retrieval

### 3.1 Word Embeddings and Document Embeddings

**What You'll Learn:**
- Word embeddings (Word2Vec, GloVe)
- Sentence embeddings
- Document embeddings
- Dense representation advantages
- Why dense vectors matter for retrieval

**Conceptual Bridge:**

```
Sparse Retrieval:
Query: "machine learning"
Match: Documents containing "machine" OR "learning"
Limitation: Doesn't capture meaning

Dense Retrieval:
Query: [0.2, -0.5, 0.8, ...] (embedding vector)
Documents also as embeddings
Similarity: Cosine/dot product of vectors
Advantage: Captures semantic meaning
```

**Learning Resources:**
1. **"Word2vec Explained" - Chris McCormick**
   - Best intuitive explanation of embeddings
   - http://mccormickml.com/2016/04/19/word2vec-tutorial-the-skip-gram-model/

2. **"An Illustrated Word2vec" - Jay Alammar**
   - Visual explanations
   - https://jalammar.github.io/illustrated-word2vec/

3. **Stanford CS224N: NLP with Deep Learning**
   - Lecture 2: Word Vectors
   - YouTube available

4. **Hugging Face: Sentence Transformers Documentation**
   - https://www.sbert.net/
   - Modern sentence embeddings

**Hands-on Exercise:**
```python
# Exercise 3.1: Working with embeddings

# First: Pre-trained word embeddings
from gensim.models import KeyedVectors

# Load pre-trained Word2Vec vectors
# Download: https://github.com/nicholas-leonard/word2vec/
# Note: File is ~1.5GB

# For quick testing, use smaller models:
from sentence_transformers import SentenceTransformer

# Load sentence transformer
model = SentenceTransformer('all-MiniLM-L6-v2')

# Encode documents
documents = [
    "Machine learning is a subset of artificial intelligence",
    "Deep learning uses neural networks",
    "Natural language processing handles text data",
]

embeddings = model.encode(documents)  # Shape: (3, 384)

# Encode query
query = "What is machine learning?"
query_embedding = model.encode(query)

# Compute similarities
import numpy as np

def get_top_k_similar(query_embedding, embeddings, k=2):
    """Find top-k most similar documents"""
    scores = np.dot(embeddings, query_embedding)
    top_indices = np.argsort(scores)[::-1][:k]
    return top_indices, scores[top_indices]

top_indices, scores = get_top_k_similar(query_embedding, embeddings)

# Task: Implement cosine similarity version
# Task: Compare different embedding models (all-MiniLM, all-mpnet, etc.)
# Task: Visualize embeddings using t-SNE or UMAP
```


 
### 3.2 Dense Retrieval Fundamentals

**What You'll Learn:**
- Bi-encoder architecture
- Cross-encoder architecture
- Dual-encoder systems
- When to use dense vs. sparse retrieval
- Comparison: dense vs. sparse performance

**Architecture Comparison:**

```
BI-ENCODER (Dual-Encoder):
Query → [Encoder] → Query Embedding
Document → [Encoder] → Document Embedding
Similarity = cos(Query_emb, Doc_emb)
✓ Fast at inference (pre-compute embeddings)
✗ Limited expressiveness (separate encoders)

CROSS-ENCODER:
[Query, Document] → [BERT-like Model] → Relevance Score
✓ Very expressive (joint reasoning)
✗ Slow (must compute for each query-doc pair)

HYBRID:
- Use bi-encoder for initial retrieval (fast)
- Use cross-encoder for reranking (accurate)
```

**Learning Resources:**
1. **"Densely Connected Question Answering"** - Lee et al., 2019
   - Seminal paper on dense retrieval
   - https://arxiv.org/abs/1904.04357

2. **"DPR: Dense Passage Retrieval"** - Karpukhin et al., 2020
   - Key paper in dense retrieval
   - https://arxiv.org/abs/2004.04906

3. **"Sentence-BERT: Semantic Textual Similarity"** - Reimers & Gupta, 2019
   - Introduction to modern sentence embeddings
   - https://arxiv.org/abs/1908.10084

4. **Hugging Face Course: Dense Passage Retrieval**
   - https://huggingface.co/course/chapter5/
   - Practical implementation

**Hands-on Exercise:**
```python
# Exercise 3.2: Building a dense retriever

from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class DenseRetriever:
    """Simple dense retriever using sentence embeddings"""
    
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.documents = []
        self.embeddings = None
    
    def add_documents(self, documents):
        """Encode and store documents"""
        self.documents = documents
        self.embeddings = self.model.encode(
            documents, 
            convert_to_tensor=True,
            show_progress_bar=True
        )
    
    def retrieve(self, query, top_k=5):
        """Retrieve top-k documents for query"""
        query_embedding = self.model.encode(query, convert_to_tensor=True)
        
        # Compute similarities
        similarities = cosine_similarity(
            [query_embedding.cpu().numpy()],
            self.embeddings.cpu().numpy()
        )[0]
        
        # Get top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = [
            {
                'index': idx,
                'document': self.documents[idx],
                'score': similarities[idx]
            }
            for idx in top_indices
        ]
        
        return results

# Test implementation
documents = [
    "The Eiffel Tower is located in Paris, France.",
    "Paris is the capital of France.",
    "Machine learning is a type of artificial intelligence.",
    "AI applications include computer vision and NLP."
]

retriever = DenseRetriever()
retriever.add_documents(documents)

results = retriever.retrieve("Where is the Eiffel Tower?", top_k=2)
for r in results:
    print(f"Score: {r['score']:.3f} | {r['document']}")

# Task: Implement batch processing for large document collections
# Task: Add metadata filtering
# Task: Compare results with BM25
```

---

# PHASE 2: CORE RETRIEVAL METHODS (Weeks 4-7)

## Week 4: Deep Dive into Dense Retrieval

### 4.1 Advanced Embedding Models

**What You'll Learn:**
- Different embedding architectures
- Training objectives for embeddings
- Contrastive learning
- Hard negative mining
- Evaluating embedding quality

**Key Model Families:**

```
1. SENTENCE-TRANSFORMERS (SBERT)
   - Fine-tuned on semantic similarity tasks
   - Models: all-MiniLM, all-mpnet, all-roberta
   - Fast, good general-purpose

2. DENSE PASSAGE RETRIEVAL (DPR)
   - Trained on QA pairs
   - Better for question-answering
   - Published by Facebook AI

3. CONTRIEVER (Meta)
   - Contrastive learning approach
   - Unsupervised / weakly supervised
   - https://arxiv.org/abs/2112.09118

4. E5 EMBEDDINGS (Microsoft)
   - Trained on diverse tasks
   - Multilingual versions
   - State-of-the-art performance

5. BGE EMBEDDINGS (BAAI)
   - Large model (300+GB)
   - Excellent retrieval performance
   - https://huggingface.co/BAAI/bge-large-en-v1.5
```

**Learning Resources:**
1. **Hugging Face Massive Text Embedding Benchmark (MTEB)**
   - https://huggingface.co/spaces/mteb/leaderboard
   - Compare embedding models objectively

2. **"Contrastive Learning as Supervised Learning"** - Arora et al.
   - Theory behind contrastive methods
   - https://arxiv.org/abs/2006.07733

3. **"CoCondenser: A Self-Supervised Dense Retriever"**
   - https://arxiv.org/abs/2104.08253

**Hands-on Exercise:**
```python
# Exercise 4.1: Evaluate and compare embedding models

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Load different models
models_to_test = [
    'all-MiniLM-L6-v2',        # Fast, small
    'all-mpnet-base-v2',       # Larger, better quality
    'sentence-t5-large',       # T5-based
]

# Test data: queries and relevant documents
test_queries = [
    "What is machine learning?",
    "How do neural networks work?",
    "Explain deep learning",
]

documents = [
    "Machine learning is a subset of AI that learns from data.",
    "Neural networks are inspired by biological neurons.",
    "Deep learning uses multi-layer neural networks.",
    "Python is a programming language.",
    "The Earth orbits around the Sun.",
]

# Ground truth: which documents are relevant
relevance = [
    [True, False, False, False, False],      # Query 0
    [False, True, False, False, False],      # Query 1
    [False, False, True, False, False],      # Query 2
]

# Evaluate each model
for model_name in models_to_test:
    print(f"\nEvaluating {model_name}...")
    model = SentenceTransformer(model_name)
    
    query_embeddings = model.encode(test_queries)
    doc_embeddings = model.encode(documents)
    
    similarities = cosine_similarity(query_embeddings, doc_embeddings)
    
    # Calculate Recall@1
    recalls = []
    for q_idx, query_sims in enumerate(similarities):
        top_doc_idx = np.argmax(query_sims)
        is_relevant = relevance[q_idx][top_doc_idx]
        recalls.append(is_relevant)
    
    avg_recall = np.mean(recalls)
    print(f"Recall@1: {avg_recall:.3f}")

# Task: Implement Recall@K, Precision@K metrics
# Task: Create embedding visualization
# Task: Test on domain-specific data
```

---

### 4.2 Retrieval with Vector Databases

**What You'll Learn:**
- Vector database concepts
- Popular vector databases (Pinecone, Weaviate, Qdrant, Milvus)
- Approximate Nearest Neighbor search
- Indexing strategies
- Scalability considerations

**Key Concepts:**

```
WHY VECTOR DATABASES?
- Billions of documents need fast similarity search
- Storing full matrices is infeasible
- Need indexed structure for O(1) or O(log n) lookup
- Trade accuracy for speed (Approximate Nearest Neighbor)

VECTOR DB OPTIONS:
1. Standalone (Weaviate, Qdrant, Milvus)
2. Cloud (Pinecone, Vespa)
3. Libraries (FAISS, Annoy, ScaNN)
4. Traditional DB extensions (pgvector for PostgreSQL)
```

**Learning Resources:**
1. **Weaviate Documentation**
   - https://weaviate.io/developers/weaviate/
   - Comprehensive vector DB guide

2. **Pinecone Learning Resources**
   - https://docs.pinecone.io/
   - Vector indexing explanations

3. **"Billion-Scale Similarity Search with GPUs"** - Johnson et al.
   - FAISS paper (Facebook's library)
   - https://arxiv.org/abs/1702.08734

4. **Qdrant Documentation**
   - https://qdrant.tech/documentation/
   - Open-source alternative

**Hands-on Exercise:**
```python
# Exercise 4.2: Working with vector databases

# Option 1: Use FAISS (local, free)
import numpy as np
from faiss import FAISS
from sentence_transformers import SentenceTransformer

# Prepare data
documents = [
    "Machine learning is AI that learns from data",
    "Neural networks mimic biological neurons",
    "Python is used for data science",
    # ... add more documents
]

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(documents)

# Create FAISS index
dimension = embeddings.shape[1]
index = FAISS.IndexFlatL2(dimension)  # L2 distance
index.add(np.array(embeddings))

# Search
query_embedding = model.encode("What is machine learning?")
distances, indices = index.search(np.array([query_embedding]), k=3)

for dist, idx in zip(distances[0], indices[0]):
    print(f"Distance: {dist:.3f} | {documents[idx]}")

# Option 2: Use Weaviate (if installed)
"""
import weaviate

client = weaviate.Client("http://localhost:8080")

# Create class schema
schema = {
    "class": "Document",
    "properties": [
        {"name": "content", "dataType": ["text"]},
        {"name": "source", "dataType": ["text"]},
    ],
}
client.schema.create_class(schema)

# Add objects
for i, doc in enumerate(documents):
    client.data_object.create(
        class_name="Document",
        data_object={
            "content": doc,
            "source": f"doc_{i}",
        }
    )

# Query
query = "Machine learning concepts"
results = client.query.get("Document", ["content"]).with_near_text(
    {"concepts": [query]}
).with_limit(3).do()
"""

# Task: Benchmark FAISS vs other indexes
# Task: Implement with metadata filtering
# Task: Test with real embeddings from DPR or E5
```

---

## Week 5: Hybrid Retrieval Methods

### 5.1 Combining Dense and Sparse Retrieval

**What You'll Learn:**
- Why hybrid is better than either alone
- Different fusion strategies
- Reciprocal Rank Fusion (RRF)
- Normalizing scores from different systems
- When to use hybrid retrieval

**The Intuition:**

```
SPARSE (BM25):
✓ Great for exact keyword matches
✓ Handles rare terms well
✓ Interpretable
✗ Misses semantic similarity
✗ Sensitive to vocabulary mismatch

DENSE (Embeddings):
✓ Captures semantic meaning
✓ Handles synonyms
✓ Language-agnostic
✗ Poor at exact matches
✗ Computational cost

HYBRID:
Combine both for complementary strengths
Example: 70% dense + 30% sparse
Or: Dense for initial retrieval, BM25 for diversity
```

**Learning Resources:**
1. **"Hybrid Retrieval for RAG"** - LlamaIndex Blog
   - https://docs.llamaindex.ai/en/latest/getting_started/concepts.html
   - Practical hybrid approaches

2. **"Reciprocal Rank Fusion Without Relevance"** - Cormack et al., 2009
   - Theoretical foundation for RRF
   - https://plg.uwaterloo.ca/~gvcormac/cormacksigirforum09.pdf

3. **Elasticsearch Hybrid Search Guide**
   - https://www.elastic.co/guide/en/machine-learning/current/ml-nlp-text-similarity.html

**Hands-on Exercise:**
```python
# Exercise 5.1: Implement hybrid retrieval with RRF

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

class HybridRetriever:
    """Combine dense and sparse retrieval"""
    
    def __init__(self, documents):
        self.documents = documents
        
        # Initialize sparse retriever (BM25)
        tokenized_docs = [doc.split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized_docs)
        
        # Initialize dense retriever
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.embeddings = self.encoder.encode(documents)
    
    def sparse_retrieve(self, query, top_k=10):
        """BM25-based retrieval"""
        scores = self.bm25.get_scores(query.split())
        top_indices = np.argsort(scores)[::-1][:top_k]
        return top_indices, scores[top_indices]
    
    def dense_retrieve(self, query, top_k=10):
        """Dense embedding retrieval"""
        from sklearn.metrics.pairwise import cosine_similarity
        
        query_embedding = self.encoder.encode(query)
        scores = cosine_similarity(
            [query_embedding], 
            self.embeddings
        )[0]
        top_indices = np.argsort(scores)[::-1][:top_k]
        return top_indices, scores[top_indices]
    
    def rrf_fusion(self, sparse_indices, dense_indices, k=60):
        """
        Reciprocal Rank Fusion
        RRF(d) = sum(1 / (k + rank(d)))
        where k is typically 60
        """
        rrf_scores = {}
        
        # Add sparse scores
        for rank, idx in enumerate(sparse_indices, 1):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (k + rank)
        
        # Add dense scores
        for rank, idx in enumerate(dense_indices, 1):
            rrf_scores[idx] = rrf_scores.get(idx, 0) + 1 / (k + rank)
        
        # Sort by combined score
        sorted_results = sorted(
            rrf_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        return [idx for idx, score in sorted_results]
    
    def retrieve(self, query, top_k=10, method='rrf'):
        """Hybrid retrieval"""
        sparse_indices, _ = self.sparse_retrieve(query, top_k)
        dense_indices, _ = self.dense_retrieve(query, top_k)
        
        if method == 'rrf':
            hybrid_indices = self.rrf_fusion(sparse_indices, dense_indices)[:top_k]
        elif method == 'weighted':
            # Weighted combination (different fusion)
            pass
        
        return [self.documents[idx] for idx in hybrid_indices]

# Test
documents = [
    "Machine learning fundamentals explained",
    "Deep learning with neural networks",
    "Natural language processing basics",
    "Computer vision applications",
]

retriever = HybridRetriever(documents)
results = retriever.retrieve("machine learning")

# Task: Implement weighted score fusion (alpha * sparse + (1-alpha) * dense)
# Task: Test different alpha values
# Task: Implement normalized fusion
# Task: Compare RRF vs weighted approaches
```

---

### 5.2 Query Expansion and Query Rewriting

**What You'll Learn:**
- Query expansion techniques
- Query rewriting for clarity
- Pseudo-relevance feedback
- Semantic query expansion
- Practical implementations

**Concepts:**

```
QUERY EXPANSION:
Original: "machine learning"
Expanded: "machine learning" + "statistical learning" + "AI" + "neural networks"
Purpose: Catch more relevant documents

QUERY REWRITING:
Original: "best books to read"
Rewritten: "high-rated fiction novels" + "recommended science books"
Purpose: Clarify intent

PSEUDO-RELEVANCE FEEDBACK (PRF):
1. Retrieve top-k documents
2. Extract terms from these documents
3. Add these terms to query
4. Retrieve again (with expanded query)
Self-improvement without manual feedback
```

**Learning Resources:**
1. **"Query Expansion for Information Retrieval"** - IIR Chapter 9
   - https://nlp.stanford.edu/IR-book/

2. **"Improving Retrieval with Pseudo-Relevance Feedback"** - Lavrenko & Croft
   - https://ciir-publications.cs.umass.edu/pdf/ir111.pdf

3. **LLMs for Query Expansion**
   - Modern approach using language models
   - Blog: "Query Expansion using LLMs" - LlamaIndex

**Hands-on Exercise:**
```python
# Exercise 5.2: Query expansion and rewriting

from sentence_transformers import SentenceTransformer, util
import numpy as np

class QueryExpander:
    """Expand queries using semantic similarity"""
    
    def __init__(self, documents, encoder_name='all-MiniLM-L6-v2'):
        self.documents = documents
        self.encoder = SentenceTransformer(encoder_name)
        self.doc_embeddings = self.encoder.encode(documents)
    
    def pseudo_relevance_feedback(self, query, top_k_initial=5, 
                                  expansion_terms=3):
        """
        PRF: Use top documents to expand query
        """
        # Initial retrieval
        query_embedding = self.encoder.encode(query)
        similarities = util.pytorch_cos_sim(query_embedding, self.doc_embeddings)
        
        top_indices = np.argsort(similarities[0].numpy())[::-1][:top_k_initial]
        top_docs = [self.documents[idx] for idx in top_indices]
        
        # Extract expansion terms
        # Simple: take nouns from top documents
        from nltk.tokenize import word_tokenize
        from nltk.tag import pos_tag
        from nltk.corpus import wordnet
        
        # For simplicity, use embeddings of docs to find similar terms
        expansion_docs = top_docs
        
        # Concatenate top documents
        combined_text = " ".join(expansion_docs)
        expansion_query = f"{query} {combined_text[:100]}"  # Simple expansion
        
        return expansion_query
    
    def semantic_query_expansion(self, query, num_expansions=3):
        """
        Generate semantically similar queries
        """
        query_embedding = self.encoder.encode(query)
        
        # Create variations of the query
        expansions = [query]  # Include original
        
        # Similarity to documents gives us semantic space
        similarities = util.pytorch_cos_sim(query_embedding, self.doc_embeddings)
        
        # Get diverse documents (not just similar)
        sorted_indices = np.argsort(similarities[0].numpy())[::-1]
        
        # Extract unique phrases/concepts from diverse documents
        for idx in sorted_indices[:num_expansions]:
            # Extract key phrases (simplified)
            doc = self.documents[idx]
            words = doc.split()[:3]  # First 3 words
            expansion = " ".join(words)
            if expansion not in expansions:
                expansions.append(expansion)
        
        return expansions

# Test
documents = [
    "Deep learning neural networks",
    "Machine learning algorithms",
    "Artificial intelligence systems",
    "Statistical learning methods",
    "Computer vision models",
]

expander = QueryExpander(documents)

# PRF
original_query = "machine learning"
expanded = expander.pseudo_relevance_feedback(original_query)
print(f"Original: {original_query}")
print(f"Expanded: {expanded}")

# Semantic expansion
expansions = expander.semantic_query_expansion(original_query)
print(f"Semantic variations: {expansions}")

# Task: Implement using LLM for query rewriting
# Task: Create a query expansion evaluation dataset
# Task: Test impact on retrieval performance
```

---

## Week 6: Reranking and Ranking

### 6.1 Cross-Encoders and Reranking

**What You'll Learn:**
- Difference between bi-encoders and cross-encoders
- Reranking as a retrieval pipeline stage
- Cross-encoder models and training
- When to apply reranking
- Reranking effectiveness and tradeoffs

**Architecture Comparison Deep Dive:**

```
BI-ENCODER (Initial Retrieval):
Input: Query and Document separately
[Query] → Encoder_Q → Q_embedding
[Doc] → Encoder_D → D_embedding
Score = cos(Q_embedding, D_embedding)

Time: O(N) for N documents (parallel)
Can pre-compute embeddings

CROSS-ENCODER (Reranking):
Input: [Query, Document] as single sequence
[Query + Doc] → BERT-like → Score (0-1)

Time: O(N) for N documents (sequential for each doc)
Must compute for each query-doc pair
More expressive: joint reasoning about relevance

TYPICAL PIPELINE:
1. Dense retrieval: 1000 docs → 100 docs (fast)
2. Cross-encoder reranking: 100 docs → 10 docs (accurate)
```

**Learning Resources:**
1. **"Sentence-BERT: Cross-Encoders"** - SBERT Documentation
   - https://www.sbert.net/docs/usage/models.html#cross-encoders
   - Clear examples

2. **"Exploring the Limits of Transfer Learning"** - Devlin et al.
   - BERT architecture foundation
   - https://arxiv.org/abs/1810.04805

3. **Cohere Reranker Documentation**
   - https://docs.cohere.com/reference/rerank
   - Production reranker API

**Popular Reranker Models:**

```
1. SENTENCE-TRANSFORMERS CROSS-ENCODERS
   - cross-encoder/ms-marco-TinyBERT-L-2-v2
   - cross-encoder/qnli-distilroberta-base
   - cross-encoder/ms-marco-MiniLM-L-12-v2

2. COHERE RERANKER
   - Proprietary, API-based
   - Optimized for relevance ranking

3. BGE-RERANKER (BAAI)
   - bge-reranker-base
   - bge-reranker-large
   - Open-source alternative

4. JINA-RERANKER
   - jina-reranker-v1-base-en
   - Optimized for retrieval

5. RANKGPT (Using LLMs)
   - Use GPT/Claude for ranking
   - More capable but expensive
```

**Hands-on Exercise:**
```python
# Exercise 6.1: Implement reranking pipeline

from sentence_transformers import CrossEncoder, SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class RerankingPipeline:
    """Dense retrieval + cross-encoder reranking"""
    
    def __init__(self, documents):
        self.documents = documents
        
        # Stage 1: Dense retriever (bi-encoder)
        self.bi_encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.embeddings = self.bi_encoder.encode(documents)
        
        # Stage 2: Reranker (cross-encoder)
        self.cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    
    def dense_retrieve(self, query, top_k=100):
        """Initial retrieval using bi-encoder"""
        query_embedding = self.bi_encoder.encode(query)
        
        similarities = cosine_similarity(
            [query_embedding],
            self.embeddings
        )[0]
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return top_indices
    
    def rerank(self, query, candidate_indices, top_k=10):
        """Rerank candidates using cross-encoder"""
        candidates = [self.documents[idx] for idx in candidate_indices]
        
        # Prepare query-document pairs
        pairs = [[query, doc] for doc in candidates]
        
        # Score pairs
        scores = self.cross_encoder.predict(pairs)
        
        # Get top-k by reranked score
        top_indices_of_candidates = np.argsort(scores)[::-1][:top_k]
        
        # Map back to original indices
        final_indices = [
            candidate_indices[idx] for idx in top_indices_of_candidates
        ]
        
        return final_indices, scores[top_indices_of_candidates]
    
    def retrieve(self, query, num_initial_results=100, top_k=10):
        """Full retrieval pipeline"""
        # Stage 1: Dense retrieval
        initial_results = self.dense_retrieve(query, top_k=num_initial_results)
        
        # Stage 2: Reranking
        final_indices, scores = self.rerank(query, initial_results, top_k=top_k)
        
        return [
            {
                'index': idx,
                'document': self.documents[idx],
                'score': score
            }
            for idx, score in zip(final_indices, scores)
        ]

# Test
documents = [
    "Machine learning is about training models on data",
    "Deep learning uses neural networks with multiple layers",
    "Natural language processing handles text data",
    "Computer vision processes images and videos",
    "Reinforcement learning learns through interaction",
    "The capital of France is Paris",
    "Python is a programming language",
]

pipeline = RerankingPipeline(documents)
results = pipeline.retrieve("Tell me about machine learning", top_k=3)

for r in results:
    print(f"Score: {r['score']:.3f} | {r['document']}")

# Task: Compare performance with and without reranking
# Task: Benchmark speed tradeoffs
# Task: Test different reranker models
# Task: Implement threshold filtering (only keep score > threshold)
```

---

### 6.2 Reranker Models and Fine-tuning

**What You'll Learn:**
- Training cross-encoders
- Synthetic data for reranker training
- Fine-tuning on domain data
- Evaluating reranker quality
- Production deployment considerations

**Training Objectives:**

```
POINTWISE RANKING:
- Predict relevance score for [query, doc] pair
- Loss: MSE or Classification loss
- Pros: Simple, fast
- Cons: Doesn't consider ranking

PAIRWISE RANKING:
- Predict which doc is more relevant
- Compare [query, doc_A] vs [query, doc_B]
- Loss: Margin ranking loss
- Pros: Considers relative ranking
- Cons: Quadratic complexity

LISTWISE RANKING:
- Rank entire list of documents
- Loss: ListNet, LambdaRank, etc.
- Pros: Optimizes ranking directly
- Cons: Complex, slower
```

**Learning Resources:**
1. **"Learning to Rank" - Tie-Yan Liu, Microsoft Research**
   - Comprehensive guide to ranking
   - Free book: https://www.microsoft.com/en-us/research/publication/learning-to-rank-from-pairwise-approach-to-listwise-approach/

2. **Sentence-BERT: Training Cross-Encoders**
   - https://www.sbert.net/docs/training/cross_encoder/

3. **Papers: Recent Reranking Models**
   - BGE-Reranker: https://arxiv.org/abs/2402.12420
   - Jina Reranker: https://huggingface.co/jinaai/jina-reranker-v1-base-en

**Hands-on Exercise:**
```python
# Exercise 6.2: Fine-tune a cross-encoder for your domain

from sentence_transformers import CrossEncoder
from sentence_transformers.losses import CosineSimilarityLoss
import torch
from torch.utils.data import DataLoader
from sentence_transformers import InputExample

# Prepare training data
# Format: (query, document, relevance_score)
train_examples = [
    InputExample(texts=['how to learn machine learning', 
                        'Machine learning tutorial for beginners'],
                 label=0.9),
    InputExample(texts=['how to learn machine learning',
                        'The capital of France is Paris'],
                 label=0.1),
    InputExample(texts=['best programming language',
                        'Python for data science'],
                 label=0.8),
    InputExample(texts=['best programming language',
                        'The history of ancient Rome'],
                 label=0.0),
    # Add more examples...
]

# Create DataLoader
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=16)

# Load and fine-tune model
model = CrossEncoder('cross-encoder/qnli-distilroberta-base')

# Fine-tune
warmup_steps = 100
num_epochs = 1

model.fit(
    train_dataloader,
    epochs=num_epochs,
    warmup_steps=warmup_steps,
)

# Evaluate on test data
test_pairs = [
    ['machine learning basics', 'Introduction to machine learning'],
    ['machine learning basics', 'Cooking recipes for beginners'],
]

test_scores = model.predict(test_pairs)
print("Test scores:", test_scores)

# Task: Create synthetic training data using:
#   - LLM to generate queries
#   - BM25 to find hard negatives
#   - Manual annotation for positive examples
# Task: Implement pairwise training loss
# Task: Evaluate on MS-MARCO dataset
# Task: Implement calibration of scores
```

---

## Week 7: Metadata Filtering and Advanced Indexing

### 7.1 Metadata Filtering in Retrieval

**What You'll Learn:**
- Filtering as part of retrieval pipeline
- Metadata schema design
- Combining filtering with ranking
- Efficiency of filtered search
- Pre-filtering vs post-filtering strategies

**Concepts:**

```
METADATA FILTERING:
Query: "machine learning papers" + Filter: year >= 2020
1. Retrieve all docs about machine learning
2. Filter to documents from 2020+
3. Return top-k filtered results

METADATA EXAMPLES:
- Document type (arxiv, blog, tutorial)
- Publication date
- Author/source
- Domain/topic tags
- Language
- Quality score

FILTERING STRATEGIES:
1. PRE-FILTERING (Efficient)
   - Apply filter first to reduce search space
   - Only search relevant subset
   - Fast but may miss borderline results

2. POST-FILTERING (Flexible)
   - Retrieve top-k without filter
   - Filter results
   - May need more results initially

3. HYBRID
   - Use filter hints during ranking
   - Boost documents matching filter
```

**Learning Resources:**
1. **Weaviate: Where Filters**
   - https://weaviate.io/developers/weaviate/search/filters
   - Practical filtering examples

2. **Qdrant: Filtering**
   - https://qdrant.tech/documentation/concepts/filtering/
   - Vector DB filtering patterns

3. **Elasticsearch: Query and Filter Context**
   - https://www.elastic.co/guide/en/elasticsearch/reference/current/query-filter-context.html

**Hands-on Exercise:**
```python
# Exercise 7.1: Implement metadata filtering

from dataclasses import dataclass
from typing import List, Dict, Any
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime

@dataclass
class Document:
    id: str
    text: str
    embedding: np.ndarray = None
    metadata: Dict[str, Any] = None

class FilteredRetriever:
    """Retriever with metadata filtering support"""
    
    def __init__(self, encoder_name='all-MiniLM-L6-v2'):
        self.encoder = SentenceTransformer(encoder_name)
        self.documents: List[Document] = []
    
    def add_document(self, doc_id: str, text: str, 
                     metadata: Dict[str, Any] = None):
        """Add document with metadata"""
        embedding = self.encoder.encode(text)
        doc = Document(
            id=doc_id,
            text=text,
            embedding=embedding,
            metadata=metadata or {}
        )
        self.documents.append(doc)
    
    def apply_filters(self, filters: Dict[str, Any]) -> List[int]:
        """Apply metadata filters, return matching doc indices"""
        matching_indices = []
        
        for idx, doc in enumerate(self.documents):
            matches = True
            
            for filter_key, filter_value in filters.items():
                if filter_key not in doc.metadata:
                    matches = False
                    break
                
                meta_value = doc.metadata[filter_key]
                
                # Support different filter types
                if isinstance(filter_value, dict):
                    # Range query: {'$gte': 2020, '$lte': 2023}
                    if '$gte' in filter_value and meta_value < filter_value['$gte']:
                        matches = False
                        break
                    if '$lte' in filter_value and meta_value > filter_value['$lte']:
                        matches = False
                        break
                elif isinstance(filter_value, list):
                    # IN query: ['arxiv', 'blog']
                    if meta_value not in filter_value:
                        matches = False
                        break
                else:
                    # Exact match
                    if meta_value != filter_value:
                        matches = False
                        break
            
            if matches:
                matching_indices.append(idx)
        
        return matching_indices
    
    def retrieve(self, query: str, filters: Dict[str, Any] = None, 
                 top_k: int = 5):
        """Retrieve with optional filtering"""
        
        # Encode query
        query_embedding = self.encoder.encode(query)
        
        # Get candidate indices (all or filtered)
        if filters:
            candidate_indices = self.apply_filters(filters)
        else:
            candidate_indices = list(range(len(self.documents)))
        
        if not candidate_indices:
            return []
        
        # Get embeddings for candidates
        candidate_embeddings = np.array([
            self.documents[idx].embedding for idx in candidate_indices
        ])
        
        # Compute similarities
        similarities = cosine_similarity(
            [query_embedding],
            candidate_embeddings
        )[0]
        
        # Get top-k
        top_local_indices = np.argsort(similarities)[::-1][:top_k]
        top_global_indices = [candidate_indices[i] for i in top_local_indices]
        
        results = []
        for idx in top_global_indices:
            doc = self.documents[idx]
            results.append({
                'id': doc.id,
                'text': doc.text,
                'metadata': doc.metadata,
                'score': similarities[top_local_indices[len(results)]]
            })
        
        return results

# Test
retriever = FilteredRetriever()

# Add documents with metadata
retriever.add_document(
    'arxiv_2023_01',
    'Deep learning with transformers',
    {'source': 'arxiv', 'year': 2023, 'category': 'nlp'}
)
retriever.add_document(
    'blog_2021_01',
    'Machine learning basics',
    {'source': 'blog', 'year': 2021, 'category': 'ml'}
)
retriever.add_document(
    'arxiv_2020_01',
    'Neural network training',
    {'source': 'arxiv', 'year': 2020, 'category': 'dl'}
)

# Query with filters
results = retriever.retrieve(
    'machine learning',
    filters={'source': 'arxiv', 'year': {'$gte': 2020}}
)

for r in results:
    print(f"{r['id']}: {r['text']} (score: {r['score']:.3f})")

# Task: Support nested metadata
# Task: Implement LIKE queries for text
# Task: Combine filter boost (filters affect scoring, not just filtering)
```

---

# PHASE 3: ADVANCED RETRIEVAL TECHNIQUES (Weeks 8-11)

## Week 8: Approximate Nearest Neighbor (ANN) Algorithms

### 8.1 Understanding ANN Search

**What You'll Learn:**
- Why we need approximation
- Exact vs approximate search tradeoffs
- Different ANN approaches
- Complexity analysis
- Choosing the right ANN algorithm

**The Problem:**

```
EXACT NEAREST NEIGHBOR:
- Brute force: Compare query to all N vectors
- Complexity: O(N × D) where D = dimension
- For 1B vectors × 768 dimensions: Prohibitive

ANN SOLUTIONS:
Trade accuracy for speed
Example: Find 99% of true top-k in 1% of the time

RECALL@K:
How many of the true top-k are in our approximate top-k
Typical: 90-99% recall targets
```

**Common ANN Approaches:**

```
1. LSH (Locality Sensitive Hashing)
   - Hash vectors into buckets
   - Similar vectors → same bucket
   - Time: O(1) lookup, O(1) hashing
   - Memory: O(NK) for K hash functions

2. HNSW (Hierarchical Navigable Small World)
   - Graph-based navigation
   - Multi-layer structure
   - Time: O(log N)
   - Most popular for production

3. IVF (Inverted File Index)
   - Cluster vectors (K-means)
   - Search nearest cluster + nearby clusters
   - Time: O(K + |C|) where C = cluster size
   - Memory efficient

4. FAISS (Facebook AI Similarity Search)
   - Composite indexes (IVF + PQ)
   - GPU acceleration
   - Highly optimized
  
5. SCANN (Scalable Nearest Neighbors)
   - Google's approach
   - Learned quantization
   - State-of-the- art
```

**Learning Resources:**
1. **"Approximate Nearest Neighbors with Locality Sensitive Hashing"** - MIT OpenCourseWare
   - https://ocw.mit.edu/
   - Search: LSH

2. **"Efficient and Robust Approximate Nearest Neighbor Search"** - HNSW Paper
   - Malkov & Yashunin, 2018
   - https://arxiv.org/abs/1802.02413

3. **FAISS Tutorial**
   - https://github.com/facebookresearch/faiss/wiki
   - Comprehensive guide with examples

4. **Qdrant: Indexing Strategies**
   - https://qdrant.tech/documentation/concepts/indexing/

**Hands-on Exercise:**
```python
# Exercise 8.1: Compare ANN algorithms

import numpy as np
import time
from sklearn.datasets import make_blobs
from sklearn.preprocessing import normalize

# Generate sample data
np.random.seed(42)
n_vectors = 100000
dimension = 768

# Create synthetic vectors
vectors, _ = make_blobs(n_samples=n_vectors, n_features=dimension, random_state=42)
vectors = normalize(vectors)

# Query vectors
query_vectors = vectors[:10]

# Method 1: Brute force (exact, slow)
def brute_force_knn(queries, all_vectors, k=10):
    from sklearn.metrics.pairwise import cosine_similarity
    start = time.time()
    similarities = cosine_similarity(queries, all_vectors)
    nearest = np.argsort(similarities, axis=1)[:, ::-1][:, :k]
    elapsed = time.time() - start
    return nearest, elapsed

# Method 2: FAISS with IVF
def faiss_ivf_knn(queries, all_vectors, k=10):
    import faiss
    start = time.time()
    
    # Create index
    nlist = 100  # number of clusters
    quantizer = faiss.IndexFlatL2(dimension)
    index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
    
    # Train and add vectors
    index.train(all_vectors.astype(np.float32))
    index.add(all_vectors.astype(np.float32))
    
    # Search
    distances, indices = index.search(queries.astype(np.float32), k)
    elapsed = time.time() - start
    
    return indices, elapsed

# Method 3: HNSW
def hnsw_knn(queries, all_vectors, k=10):
    """Using hnswlib"""
    import hnswlib
    start = time.time()
    
    # Create index
    index = hnswlib.Index(space='cosine', dim=dimension)
    index.init_index(max_elements=len(all_vectors), ef_construction=200, M=5)
    
    # Add vectors
    index.add_items(all_vectors, np.arange(len(all_vectors)))
    index.set_ef(50)
    
    # Search
    indices, distances = index.knn_query(queries, k=k)
    elapsed = time.time() - start
    
    return indices, elapsed

# Compare methods
print("Comparing ANN methods on 100K vectors...")

# Brute force (sample only for speed)
sample_size = 10000
print(f"\nBrute Force (on {sample_size} vectors):")
bf_indices, bf_time = brute_force_knn(query_vectors, vectors[:sample_size])
print(f"Time: {bf_time:.3f}s")

# FAISS IVF
print("\nFAISS IVF:")
try:
    faiss_indices, faiss_time = faiss_ivf_knn(query_vectors, vectors)
    print(f"Time: {faiss_time:.3f}s")
except ImportError:
    print("FAISS not installed. Install: pip install faiss-cpu")

# HNSW
print("\nHNSW:")
try:
    hnsw_indices, hnsw_time = hnsw_knn(query_vectors, vectors)
    print(f"Time: {hnsw_time:.3f}s")
except ImportError:
    print("hnswlib not installed. Install: pip install hnswlib")

# Evaluation: Recall@10
print("\nRecall@10 comparison (vs brute force ground truth):")
bf_truth, _ = brute_force_knn(query_vectors, vectors, k=10)
# Compare FAISS and HNSW recall...

# Task: Implement LSH
# Task: Measure recall vs speed tradeoff
# Task: Test on real embeddings
# Task: Benchmark memory usage
```

---

### 8.2 Production ANN Systems

**What You'll Learn:**
- Deploying ANN indexes
- Index updates and incremental indexing
- Distributed retrieval
- Caching strategies
- Monitoring and tuning

**Deployment Considerations:**

```
INDEX SELECTION CRITERIA:
- Query latency requirement (ms?)
- Recall target (99.9%?)
- Dataset size
- Update frequency
- Memory budget
- GPU availability

TYPICAL LATENCY BUDGETS:
- Real-time search: 50ms
- Batch processing: 1-10s
- Interactive: 100-500ms

MEMORY TRADEOFFS:
- HNSW: ~10x original vector size
- IVF: 1.5-2x original vector size
- FAISS PQ: 0.5-1x original vector size
```

**Learning Resources:**
1. **Vespa: ANN Search at Scale**
   - https://docs.vespa.ai/
   - Production search engine

2. **Kubernetes Deployment of Vector Databases**
   - Qdrant K8s docs
   - Weaviate K8s deployment

3. **"Towards Building an All-powerful Web Search Engine"** - Vespa Blog
   - Production lessons learned

**Hands-on Exercise:**
```python
# Exercise 8.2: Production-ready ANN system

import numpy as np
import hnswlib
from typing import List, Tuple
import json
import os

class ProductionANNRetriever:
    """Production-grade ANN retriever with serialization"""
    
    def __init__(self, index_path: str = './ann_index'):
        self.index_path = index_path
        self.index = None
        self.id_to_index = {}
        self.documents = {}
        self.dimension = None
    # scifithesynfig.06.01
    def create_index(self, dimension: int, max_elements: int = 1000000):
        """Create HNSW index"""
        self.dimension = dimension
        self.index = hnswlib.Index(space='cosine', dim=dimension)
        self.index.init_index(
            max_elements=max_elements,
            ef_construction=200,
            M=16
        )
        self.index.set_ef(50)  # ef parameter for search
    
    def add_documents(self, documents: List[Tuple[str, np.ndarray, dict]]):
        """
        Add documents to index
        Args:
            documents: List of (doc_id, embedding, metadata)
        """
        if self.index is None:
            raise ValueError("Create index first")
        
        embeddings = []
        ids = []
        
        for doc_id, embedding, metadata in documents:
            self.id_to_index[doc_id] = len(embeddings)
            self.documents[doc_id] = metadata
            embeddings.append(embedding)
            ids.append(len(embeddings) - 1)
        
        embeddings = np.array(embeddings, dtype=np.float32)
        self.index.add_items(embeddings, np.array(ids))
    
    def retrieve(self, query_embedding: np.ndarray, 
                 top_k: int = 10) -> List[dict]:
        """Retrieve top-k documents"""
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        indices, distances = self.index.knn_query(query_embedding, k=top_k)
        
        results = []
        # Build reverse mapping
        index_to_id = {v: k for k, v in self.id_to_index.items()}
        
        for idx, distance in zip(indices[0], distances[0]):
            doc_id = index_to_id[idx]
            results.append({
                'doc_id': doc_id,
                'similarity': 1 - distance,  # Convert distance to similarity
                'metadata': self.documents[doc_id]
            })
        
        return results
    
    def save(self, path: str):
        """Serialize index to disk"""
        os.makedirs(path, exist_ok=True)
        
        # Save HNSW index
        self.index.save_index(os.path.join(path, 'hnsw_index.bin'))
        
        # Save metadata
        metadata = {
            'id_to_index': self.id_to_index,
            'documents': self.documents,
            'dimension': self.dimension
        }
        with open(os.path.join(path, 'metadata.json'), 'w') as f:
            json.dump(metadata, f)
    
    def load(self, path: str, dimension: int):
        """Load index from disk"""
        self.dimension = dimension
        self.index = hnswlib.Index(space='cosine', dim=dimension)
        self.index.load_index(os.path.join(path, 'hnsw_index.bin'))
        self.index.set_ef(50)
        
        with open(os.path.join(path, 'metadata.json'), 'r') as f:
            metadata = json.load(f)
            self.id_to_index = metadata['id_to_index']
            self.documents = metadata['documents']

# Test
import tempfile

# Create retriever
retriever = ProductionANNRetriever()
retriever.create_index(dimension=384, max_elements=10000)

# Add sample documents
documents = [
    ('doc1', np.random.randn(384).astype(np.float32), 
     {'title': 'ML basics', 'source': 'blog'}),
    ('doc2', np.random.randn(384).astype(np.float32),
     {'title': 'DL advanced', 'source': 'paper'}),
]

retriever.add_documents(documents)

# Search
query_emb = np.random.randn(384).astype(np.float32)
results = retriever.retrieve(query_emb, top_k=2)

# Save and load
with tempfile.TemporaryDirectory() as tmpdir:
    retriever.save(tmpdir)
    
    retriever2 = ProductionANNRetriever()
    retriever2.load(tmpdir, dimension=384)
    
    results2 = retriever2.retrieve(query_emb, top_k=2)
    print("Loaded results:", results2)

# Task: Implement incremental index updates
# Task: Add caching layer
# Task: Implement batched search
# Task: Add monitoring/metrics
```

---

## Week 9: Retrieval Evaluation Metrics

### 9.1 Metrics for Ranking Systems

**What You'll Learn:**
- Ranking evaluation metrics
- Recall@K, Precision@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (NDCG)
- When to use which metric

**Core Metrics Explained:**

```
PRECISION@K:
- What fraction of top-k results are relevant?
- P@K = (relevant in top-k) / k
- Range: [0, 1]
- Use: When false positives are costly

RECALL@K:
- What fraction of all relevant documents are in top-k?
- R@K = (relevant in top-k) / (total relevant)
- Range: [0, 1]
- Use: When finding all relevant items matters

EXAMPLE:
Query: "machine learning"
Top-5 results: [ML-paper, Random-doc, ML-book, AI-article, Random-doc2]
Assume docs 1,3,4 are relevant (3 total relevant)

P@5 = 3/5 = 0.60
R@5 = 3/3 = 1.00

MEAN RECIPROCAL RANK (MRR):
- Average of reciprocal rank of first relevant result
- MRR = 1/N * Σ(1/rank_of_first_relevant)
- Range: [0, 1]
- Use: When first correct answer matters most
- Example: Search results, question answering

EXAMPLE:
Query 1: First relevant at position 1 → 1/1 = 1.0
Query 2: First relevant at position 3 → 1/3 = 0.33
Query 3: No relevant found → 0
MRR = (1.0 + 0.33 + 0) / 3 = 0.44

NDCG (Normalized Discounted Cumulative Gain):
- Accounts for ranking and relevance degrees
- Discounts results that appear lower in ranking
- DCG = Σ(rel_i / log2(i+1)) for i=1 to k
- NDCG = DCG / IDCG (ideal DCG)
- Range: [0, 1]
- Use: When relevance has gradations (not just binary)

EXAMPLE (with relevance scores: 3=perfect, 2=good, 1=ok, 0=bad):
Top 5: [rel=3, rel=2, rel=0, rel=3, rel=1]
DCG = 3/log2(2) + 2/log2(3) + 0/log2(4) + 3/log2(5) + 1/log2(6)
    = 3/1 + 2/1.58 + 0 + 3/2.32 + 1/2.58
    = 3 + 1.26 + 0 + 1.29 + 0.39
    = 5.94

If ideal ranking: [3, 3, 2, 1, 0]
IDCG = 3 + 1.89 + 0.63 + 0.39 = 5.91
NDCG@5 = 5.94 / 5.91 = 1.005 ≈ 1.0
```

**Learning Resources:**
1. **"Information Retrieval Evaluation"** - IIR Chapter 8
   - https://nlp.stanford.edu/IR-book/
   - Comprehensive metric explanations

2. **Scikit-learn Ranking Metrics**
   - https://scikit-learn.org/stable/modules/model_evaluation.html#ranking-metrics

3. **TREC: Text Retrieval Conference**
   - Official resource for IR evaluation
   - https://trec.nist.gov/

**Hands-on Exercise:**
```python
# Exercise 9.1: Implement retrieval metrics from scratch

import numpy as np
from typing import List, Set

class RankingMetrics:
    """Implement common ranking metrics"""
    
    @staticmethod
    def precision_at_k(predicted: List[int], relevant: Set[int], k: int) -> float:
        """
        Precision@K: fraction of top-k that are relevant
        
        Args:
            predicted: Ranked list of predicted indices
            relevant: Set of relevant indices
            k: Cutoff rank
        """
        top_k = set(predicted[:k])
        hits = len(top_k & relevant)
        return hits / k if k > 0 else 0.0
    
    @staticmethod
    def recall_at_k(predicted: List[int], relevant: Set[int], k: int) -> float:
        """
        Recall@K: fraction of all relevant items in top-k
        """
        top_k = set(predicted[:k])
        hits = len(top_k & relevant)
        return hits / len(relevant) if len(relevant) > 0 else 0.0
    
    @staticmethod
    def mean_reciprocal_rank(predicted: List[int], relevant: Set[int]) -> float:
        """
        MRR: reciprocal of rank of first relevant item
        """
        for rank, doc_id in enumerate(predicted, 1):
            if doc_id in relevant:
                return 1.0 / rank
        return 0.0
    
    @staticmethod
    def dcg_at_k(predicted: List[int], relevant_scores: dict, k: int) -> float:
        """
        Discounted Cumulative Gain
        
        Args:
            predicted: Ranked list
            relevant_scores: Dict mapping doc_id to relevance score
            k: Cutoff
        """
        dcg = 0.0
        for rank, doc_id in enumerate(predicted[:k], 1):
            relevance = relevant_scores.get(doc_id, 0)
            dcg += relevance / np.log2(rank + 1)
        return dcg
    
    @staticmethod
    def ndcg_at_k(predicted: List[int], relevant_scores: dict, k: int) -> float:
        """
        Normalized DCG
        """
        # Compute actual DCG
        actual_dcg = RankingMetrics.dcg_at_k(predicted, relevant_scores, k)
        
        # Compute ideal DCG (best possible ranking)
        ideal_ranking = sorted(
            relevant_scores.values(), 
            reverse=True
        )[:k]
        ideal_dcg = sum(
            rel / np.log2(rank + 1) 
            for rank, rel in enumerate(ideal_ranking, 1)
        )
        
        return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0
    
    @staticmethod
    def average_precision(predicted: List[int], relevant: Set[int]) -> float:
        """
        Average Precision: average of precisions at each relevant position
        """
        if len(relevant) == 0:
            return 0.0
        
        precision_sum = 0.0
        num_hits = 0
        
        for rank, doc_id in enumerate(predicted, 1):
            if doc_id in relevant:
                num_hits += 1
                precision_sum += num_hits / rank
        
        return precision_sum / len(relevant)

# Test metrics
predicted = [0, 1, 2, 3, 4]  # Predicted ranking
relevant = {0, 2, 3}  # Relevant documents

print("Binary Relevance Metrics:")
print(f"P@5: {RankingMetrics.precision_at_k(predicted, relevant, 5):.3f}")
print(f"R@5: {RankingMetrics.recall_at_k(predicted, relevant, 5):.3f}")
print(f"MRR: {RankingMetrics.mean_reciprocal_rank(predicted, relevant):.3f}")
print(f"AP: {RankingMetrics.average_precision(predicted, relevant):.3f}")

print("\nGraded Relevance Metrics:")
relevant_scores = {0: 3, 1: 0, 2: 2, 3: 3, 4: 1}
print(f"DCG@5: {RankingMetrics.dcg_at_k(predicted, relevant_scores, 5):.3f}")
print(f"NDCG@5: {RankingMetrics.ndcg_at_k(predicted, relevant_scores, 5):.3f}")

# Task: Implement on multiple queries
# Task: Calculate mean metrics across queries
# Task: Add statistical significance testing
# Task: Implement with sklearn comparison
```

---

### 9.2 Creating Evaluation Datasets

**What You'll Learn:**
- Relevance labeling strategies
- Creating benchmark datasets
- Active learning for annotation
- Synthetic evaluation data
- Evaluation dataset characteristics

**Annotation Approaches:**

```
1. MANUAL ANNOTATION
   - Most reliable
   - Expensive and time-consuming
   - Multiple annotators for quality
   - Inter-rater agreement metrics (Cohen's kappa, Fleiss' kappa)

2. POOLING (TREC approach)
   - Create pool from top results of multiple systems
   - Only annotate documents in pool
   - Efficient for comparing systems

3. WEAK LABELS
   - Use click data from search logs
   - User interactions as relevance signals
   - Biased but scalable

4. SYNTHETIC LABELS
   - Use LLMs to judge relevance
   - Automatic but may be imperfect
   - Good for quick evaluation

5. ACTIVE LEARNING
   - Start with small annotated set
   - System identifies most uncertain queries
   - Annotators label only uncertain cases
   - Iterative improvement
```

**Learning Resources:**
1. **"Evaluating Information Retrieval"** - Carterette et al.
   - TREC evaluation methodology
   - https://trec.nist.gov/

2. **Microsoft MS-MARCO Dataset**
   - Large-scale QA and ranking dataset
   - https://msmarco.z22.web.core.windows.net/

3. **Natural Questions Dataset**
   - Google's QA dataset
   - Real user questions with Wikipedia passages
   - https://ai.google.com/research/NaturalQuestions/

**Hands-on Exercise:**
```python
# Exercise 9.2: Create and evaluate on a benchmark dataset

import json
from typing import List, Dict
import numpy as np

class RankingDataset:
    """Create and manage ranking evaluation datasets"""
    
    def __init__(self):
        self.queries = []
        self.documents = []
        self.relevances = []  # List of dicts: {query_id: {doc_id: score}}
    
    def add_query(self, query_id: str, query_text: str):
        """Add a query"""
        self.queries.append({'id': query_id, 'text': query_text})
    
    def add_document(self, doc_id: str, text: str, metadata: dict = None):
        """Add a document"""
        self.documents.append({
            'id': doc_id,
            'text': text,
            'metadata': metadata or {}
        })
    
    def add_relevance(self, query_id: str, doc_id: str, score: int):
        """Add relevance judgment"""
        # Ensure structure exists
        while len(self.relevances) <= len(self.queries):
            self.relevances.append({})
        
        relevances_dict = self.relevances[-1] if len(self.relevances) > 0 else {}
        relevances_dict[query_id] = relevances_dict.get(query_id, {})
        relevances_dict[query_id][doc_id] = score
        
        if len(self.relevances) == 0:
            self.relevances.append(relevances_dict)
        else:
            self.relevances[-1] = relevances_dict
    
    def save(self, path: str):
        """Save dataset to JSON"""
        data = {
            'queries': self.queries,
            'documents': self.documents,
            'relevances': self.relevances
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def evaluate_system(self, predictions: Dict[str, List[str]], 
                       metric: str = 'ndcg@10') -> float:
        """
        Evaluate retrieval system predictions
        
        Args:
            predictions: {query_id: [ranked_doc_ids]}
            metric: metric to compute
        """
        # Implementation depends on metric
        pass

# Create a small test dataset
dataset = RankingDataset()

# Add queries
queries = [
    "machine learning",
    "deep learning architectures",
    "neural network training"
]

for i, q in enumerate(queries):
    dataset.add_query(f"q{i}", q)

# Add documents
documents = [
    ("d0", "Introduction to machine learning concepts"),
    ("d1", "Deep learning with convolutional networks"),
    ("d2", "Neural network optimization techniques"),
    ("d3", "Python programming basics"),
    ("d4", "Transformer architecture explained"),
]

for doc_id, text in documents:
    dataset.add_document(doc_id, text)

# Add relevances (simulated annotations)
# Query 0: "machine learning"
relevances_q0 = {
    'd0': 3,  # Perfect
    'd1': 2,  # Good
    'd2': 2,  # Good
    'd3': 0,  # Not relevant
    'd4': 1,  # Somewhat relevant
}

# Query 1: "deep learning architectures"
relevances_q1 = {
    'd1': 3,  # Perfect
    'd4': 3,  # Perfect
    'd2': 1,  # Somewhat relevant
    'd0': 1,  # Somewhat relevant
    'd3': 0,  # Not relevant
}

# Query 2: "neural network training"
relevances_q2 = {
    'd2': 3,  # Perfect
    'd0': 2,  # Good
    'd1': 2,  # Good
    'd4': 1,  # Somewhat relevant
    'd3': 0,  # Not relevant
}

# Save dataset
dataset.save('./ranking_dataset.json')
print("Dataset saved to ranking_dataset.json")

# Task: Load and evaluate predictions
# Task: Implement inter-rater agreement metrics
# Task: Create synthetic data using LLM
# Task: Implement active learning query selection
```

---

## Week 10: Query Analysis and Expansion

### 10.1 Advanced Query Understanding

**What You'll Learn:**
- Query intent classification
- Named entity recognition in queries
- Query segmentation
- Query complexity analysis
- Handling ambiguous queries

**Query Types:**

```
1. NAVIGATIONAL
   - User wants to go to specific page
   - Example: "github pytorch"
   - Solution: Exact matching

2. TRANSACTIONAL
   - User wants to perform action
   - Example: "buy laptop online"
   - Solution: Find transaction sites

3. INFORMATIONAL
   - User wants information/answer
   - Example: "how to train neural networks"
   - Solution: Find relevant docs

4. RARE/LONG-TAIL
   - Unusual queries
   - May have few relevant docs
   - Needs more aggressive expansion
```

**Learning Resources:**
1. **"Query Understanding and Analysis"** - Search engine optimization perspective
   - https://www.searchenginejournal.com/

2. **"Learning from Web Search Logs"** - MSR Papers
   - Analyzing query logs

3. **Semantic Query Understanding with BERT**
   - Using transformers for query analysis

**Hands-on Exercise:**
```python
# Exercise 10.1: Advanced query analysis

from transformers import pipeline
import numpy as np

class QueryAnalyzer:
    """Analyze and classify queries"""
    
    def __init__(self):
        # Load NER model for entity extraction
        self.ner = pipeline("ner", model="dbmdz/bert-base-cased-finetuned-conll03-english")
        
        # Load zero-shot classifier for intent
        self.classifier = pipeline("zero-shot-classification")
    
    def extract_entities(self, query: str) -> List[dict]:
        """Extract named entities from query"""
        entities = self.ner(query)
        return entities
    
    def classify_intent(self, query: str) -> dict:
        """Classify query intent"""
        candidate_labels = ["navigational", "transactional", "informational"]
        result = self.classifier(query, candidate_labels)
        return {
            'intent': result['labels'][0],
            'scores': dict(zip(result['labels'], result['scores']))
        }
    
    def analyze_query_complexity(self, query: str) -> dict:
        """Analyze query complexity"""
        tokens = query.split()
        
        analysis = {
            'query': query,
            'length': len(tokens),
            'num_words': len(tokens),
            'avg_word_length': np.mean([len(t) for t in tokens]),
            'has_numbers': any(t.isdigit() for t in tokens),
            'has_special_chars': any(not t.isalnum() for t in tokens),
        }
        
        # Classify complexity
        if len(tokens) <= 2:
            analysis['complexity'] = 'simple'
        elif len(tokens) <= 4:
            analysis['complexity'] = 'moderate'
        else:
            analysis['complexity'] = 'complex'
        
        return analysis

# Test
analyzer = QueryAnalyzer()

test_queries = [
    "machine learning",
    "how to train a neural network",
    "python machine learning library",
    "buy GPU online",
    "where is the Eiffel Tower",
]

for query in test_queries:
    print(f"\nQuery: '{query}'")
    
    # Entity extraction
    entities = analyzer.extract_entities(query)
    print(f"Entities: {[e['word'] for e in entities]}")
    
    # Intent classification
    intent = analyzer.classify_intent(query)
    print(f"Intent: {intent['intent']} ({intent['scores'][intent['intent']]:.3f})")
    
    # Complexity
    complexity = analyzer.analyze_query_complexity(query)
    print(f"Complexity: {complexity['complexity']}")

# Task: Implement query segmentation
# Task: Detect query language
# Task: Identify temporal queries ("recent", "2023", etc.)
```

---

### 10.2 Neural Query Expansion

**What You'll Learn:**
- Using neural models for expansion
- LLM-based query expansion
- Query refinement with feedback
- Balancing expansion and precision
- Controlling expansion scope

**Approaches:**

```
1. RULE-BASED
   - Synonym replacement
   - Pattern matching
   - Limited but interpretable

2. STATISTICAL
   - PMI (Pointwise Mutual Information)
   - Co-occurrence analysis
   - Word embeddings similarity

3. NEURAL
   - Seq2seq models
   - LLMs for generation
   - Contextual expansion

4. HYBRID
   - Combine multiple approaches
   - Learn to weight sources
```

**Learning Resources:**
1. **"Seq2seq for Query Expansion"** - Deep Learning for Information Retrieval
   - Academic paper (search Arxiv)

2. **"Large Language Models for Information Retrieval"** - Survey
   - https://arxiv.org/abs/2309.07597

**Hands-on Exercise:**
```python
# Exercise 10.2: Neural query expansion using LLMs

from transformers import pipeline

class NeuralQueryExpander:
    """Expand queries using neural language models"""
    
    def __init__(self):
        # Use text generation for expansion
        self.generator = pipeline(
            "text2text-generation",
            model="t5-small"
        )
    
    def expand_with_t5(self, query: str, num_expansions: int = 3) -> List[str]:
        """Use T5 for query expansion"""
        prompt = f"Generate {num_expansions} alternative ways to search for: {query}"
        
        generations = self.generator(
            prompt,
            max_length=100,
            num_beams=3,
            num_return_sequences=num_expansions
        )
        
        expansions = [g['generated_text'] for g in generations]
        return [query] + expansions  # Include original
    
    def expand_with_llm_api(self, query: str, client) -> List[str]:
        """Expand using external LLM API (e.g., OpenAI)"""
        prompt = f"""Generate 3 alternative search queries that would help find similar information to:
        "{query}"
        
        Return one query per line, without numbering."""
        
        # Example using OpenAI API (pseudocode)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=200
        )
        
        expansions = response.choices[0].message.content.split('\n')
        expansions = [e.strip() for e in expansions if e.strip()]
        
        return [query] + expansions

# Test (without API key for this example)
expander = NeuralQueryExpander()

query = "machine learning"
print(f"Original query: {query}")

try:
    expansions = expander.expand_with_t5(query, num_expansions=2)
    print(f"Expanded queries: {expansions}")
except Exception as e:
    print(f"Note: {e}")

# Task: Implement iterative expansion
# Task: Add diversity to expansions
# Task: Measure expansion quality
# Task: Control expansion aggressiveness
```

---

# PHASE 4: PRODUCTION & OPTIMIZATION (Weeks 12-16)

## Week 11-12: Building Production Retrieval Systems

### 11.1 End-to-End Retrieval Pipeline

**What You'll Learn:**
- Orchestrating multiple retrieval components
- Performance optimization
- Monitoring and observability
- A/B testing retrieval systems
- Handling edge cases

**Typical Production Pipeline:**

```
USER QUERY
   ↓
QUERY PREPROCESSING
- Tokenization
- Cleaning
- Normalization
   ↓
INTENT/TYPE DETECTION
- Navigational/Informational
- Language detection
   ↓
QUERY EXPANSION
- Synonym expansion
- Pseudo-relevance feedback
   ↓
STAGE 1: DENSE RETRIEVAL
- Encode query
- ANN search
- Get top 1000
   ↓
STAGE 2: SPARSE RETRIEVAL (optional)
- BM25 search
- Get top 1000
   ↓
FUSION (if both stages)
- Combine rankings (RRF/weighted)
- Get top 200
   ↓
METADATA FILTERING
- Apply filters
- Get top 200
   ↓
RERANKING
- Cross-encoder scoring
- Get top 10
   ↓
POST-PROCESSING
- Remove duplicates
- Apply final ranking signals
- Add metadata
   ↓
RESULTS
```

**Learning Resources:**
1. **"Building Production-Quality Search"** - Elasticsearch Blog
   - https://www.elastic.co/blog/

2. **LlamaIndex Retrieval Strategies**
   - https://docs.llamaindex.ai/
   - Multiple RAG strategies documented

3. **Vespa: Large-Scale Search and Recommendation**
   - https://docs.vespa.ai/
   - Production system design

**Hands-on Exercise:**
```python
# Exercise 11.1: Build production retrieval pipeline

from dataclasses import dataclass
from typing import List, Dict, Any
import logging
from enum import Enum
import time

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class QueryType(Enum):
    NAVIGATIONAL = "navigational"
    INFORMATIONAL = "informational"
    TRANSACTIONAL = "transactional"

@dataclass
class RetrievalResult:
    doc_id: str
    document: str
    score: float
    metadata: Dict[str, Any]
    retrieval_source: str  # For monitoring
    rank: int

class ProductionRetrievalPipeline:
    """End-to-end retrieval pipeline for production"""
    
    def __init__(self, dense_retriever, sparse_retriever, reranker):
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.reranker = reranker
        
        # Metrics
        self.metrics = {
            'total_queries': 0,
            'total_latency': 0,
            'stage_latencies': {
                'preprocessing': 0,
                'dense_retrieval': 0,
                'sparse_retrieval': 0,
                'fusion': 0,
                'reranking': 0,
                'postprocessing': 0,
            }
        }
    
    def preprocess_query(self, query: str) -> str:
        """Preprocess query"""
        start = time.time()
        
        # Tokenization, lowercasing, removing extra spaces
        processed = query.lower().strip()
        
        elapsed = time.time() - start
        self.metrics['stage_latencies']['preprocessing'] += elapsed
        
        return processed
    
    def detect_query_type(self, query: str) -> QueryType:
        """Detect query intent"""
        # Simplified implementation
        if any(word in query for word in ['where', 'location', 'find']):
            return QueryType.NAVIGATIONAL
        elif any(word in query for word in ['how', 'what', 'why']):
            return QueryType.INFORMATIONAL
        else:
            return QueryType.INFORMATIONAL  # Default
    
    def dense_retrieve(self, query: str, top_k: int = 100) -> List[tuple]:
        """Dense retrieval stage"""
        start = time.time()
        
        results = self.dense_retriever.retrieve(query, top_k=top_k)
        
        elapsed = time.time() - start
        self.metrics['stage_latencies']['dense_retrieval'] += elapsed
        
        logger.info(f"Dense retrieval: {len(results)} results in {elapsed:.3f}s")
        return results
    
    def sparse_retrieve(self, query: str, top_k: int = 100) -> List[tuple]:
        """Sparse retrieval stage"""
        start = time.time()
        
        results = self.sparse_retriever.retrieve(query, top_k=top_k)
        
        elapsed = time.time() - start
        self.metrics['stage_latencies']['sparse_retrieval'] += elapsed
        
        logger.info(f"Sparse retrieval: {len(results)} results in {elapsed:.3f}s")
        return results
    
    def fuse_results(self, dense_results: List[tuple], 
                    sparse_results: List[tuple], 
                    alpha: float = 0.5) -> List[tuple]:
        """Fuse dense and sparse results"""
        start = time.time()
        
        # Simple weighted fusion
        fused = {}
        
        for rank, (doc_id, score) in enumerate(dense_results):
            if doc_id not in fused:
                fused[doc_id] = {'score': 0, 'source': []}
            fused[doc_id]['score'] += alpha * score
            fused[doc_id]['source'].append('dense')
        
        for rank, (doc_id, score) in enumerate(sparse_results):
            if doc_id not in fused:
                fused[doc_id] = {'score': 0, 'source': []}
            fused[doc_id]['score'] += (1 - alpha) * score
            fused[doc_id]['source'].append('sparse')
        
        # Sort by fused score
        sorted_results = sorted(fused.items(), 
                              key=lambda x: x[1]['score'], 
                              reverse=True)
        
        elapsed = time.time() - start
        self.metrics['stage_latencies']['fusion'] += elapsed
        
        return [(doc_id, item['score']) for doc_id, item in sorted_results]
    
    def rerank(self, query: str, candidates: List[tuple], 
              top_k: int = 10) -> List[tuple]:
        """Reranking stage"""
        start = time.time()
        
        results = self.reranker.rerank(query, candidates, top_k=top_k)
        
        elapsed = time.time() - start
        self.metrics['stage_latencies']['reranking'] += elapsed
        
        logger.info(f"Reranking: {len(results)} results in {elapsed:.3f}s")
        return results
    
    def retrieve(self, query: str, top_k: int = 10, 
                use_dense: bool = True, use_sparse: bool = True,
                use_reranking: bool = True) -> List[RetrievalResult]:
        """Main retrieval pipeline"""
        pipeline_start = time.time()
        
        logger.info(f"Query: {query}")
        
        # Preprocessing
        query = self.preprocess_query(query)
        
        # Stage 1: Initial retrieval
        results = []
        
        if use_dense and use_sparse:
            dense_results = self.dense_retrieve(query, top_k=100)
            sparse_results = self.sparse_retrieve(query, top_k=100)
            results = self.fuse_results(dense_results, sparse_results)
        elif use_dense:
            results = self.dense_retrieve(query, top_k=100)
        elif use_sparse:
            results = self.sparse_retrieve(query, top_k=100)
        
        # Stage 2: Reranking (optional)
        if use_reranking and len(results) > 0:
            results = self.rerank(query, results[:50], top_k=top_k)
        else:
            results = results[:top_k]
        
        # Create result objects
        final_results = [
            RetrievalResult(
                doc_id=doc_id,
                document="",  # Would get from documents
                score=score,
                metadata={},
                retrieval_source="pipeline",
                rank=i+1
            )
            for i, (doc_id, score) in enumerate(results)
        ]
        
        # Metrics
        elapsed = time.time() - pipeline_start
        self.metrics['total_queries'] += 1
        self.metrics['total_latency'] += elapsed
        
        logger.info(f"Total latency: {elapsed:.3f}s")
        logger.info(f"Avg latency: {self.metrics['total_latency']/self.metrics['total_queries']:.3f}s")
        
        return final_results

# Task: Implement caching
# Task: Add monitoring alerts
# Task: Implement A/B testing framework
# Task: Add structured logging with request IDs
```

---

### 11.2 Monitoring and Debugging

**What You'll Learn:**
- Metrics and monitoring for retrieval
- Identifying retrieval issues
- Debugging low-quality results
- Performance monitoring
- User feedback integration

**Key Metrics to Monitor:**

```
RETRIEVAL METRICS:
- Recall@K: Percentage of relevant docs retrieved
- MRR: Rank of first relevant result
- Search latency: P50, P95, P99
- Index staleness: How old is indexed data

SYSTEM METRICS:
- Query volume (QPS)
- Cache hit rate
- Index size
- Memory usage
- CPU usage

QUALITY METRICS:
- Click-through rate (CTR) on results
- Dwell time on results
- Queries with 0 results
- User feedback signals

IDENTIFYING ISSUES:
- High latency → Index too large, slow network
- Low recall → Weak ranker, poor expansion
- High P99 latency → Outlier queries, cache misses
- 0 results → Query expansion needed, index gaps
```

**Learning Resources:**
1. **"Observability for Search"** - Elastic Blog
   - Monitoring search systems

2. **"Search Quality Assessment"** - Microsoft Research
   - Measuring search quality

**Hands-on Exercise:**
```python
# Exercise 11.2: Monitoring and metrics

from collections import defaultdict
from datetime import datetime
import json

class RetrievalMetricsCollector:
    """Collect and analyze retrieval metrics"""
    
    def __init__(self):
        self.queries = []
        self.metrics_by_query = defaultdict(list)
        self.latency_buckets = {
            '<50ms': [],
            '50-100ms': [],
            '100-500ms': [],
            '500-1000ms': [],
            '>1000ms': []
        }
    
    def record_query(self, query_id: str, query_text: str, 
                    latency_ms: float, results: List[dict],
                    num_relevant: int = None):
        """Record a query execution"""
        timestamp = datetime.now().isoformat()
        
        record = {
            'query_id': query_id,
            'query_text': query_text,
            'timestamp': timestamp,
            'latency_ms': latency_ms,
            'num_results': len(results),
            'num_relevant': num_relevant,
            'has_results': len(results) > 0,
        }
        
        self.queries.append(record)
        
        # Categorize latency
        if latency_ms < 50:
            bucket = '<50ms'
        elif latency_ms < 100:
            bucket = '50-100ms'
        elif latency_ms < 500:
            bucket = '100-500ms'
        elif latency_ms < 1000:
            bucket = '500-1000ms'
        else:
            bucket = '>1000ms'
        
        self.latency_buckets[bucket].append(latency_ms)
    
    def get_latency_summary(self) -> dict:
        """Get latency statistics"""
        latencies = [q['latency_ms'] for q in self.queries]
        
        import numpy as np
        return {
            'p50': np.percentile(latencies, 50),
            'p95': np.percentile(latencies, 95),
            'p99': np.percentile(latencies, 99),
            'mean': np.mean(latencies),
            'min': np.min(latencies),
            'max': np.max(latencies),
        }
    
    def get_quality_metrics(self) -> dict:
        """Get quality metrics"""
        total = len(self.queries)
        with_results = sum(1 for q in self.queries if q['has_results'])
        zero_results = total - with_results
        
        return {
            'total_queries': total,
            'queries_with_results': with_results,
            'zero_result_queries': zero_results,
            'zero_result_rate': zero_results / total if total > 0 else 0,
            'avg_results_per_query': sum(q['num_results'] for q in self.queries) / total if total > 0 else 0,
        }
    
    def identify_slow_queries(self, percentile: int = 95) -> List[dict]:
        """Identify queries in tail latency"""
        latencies = [q['latency_ms'] for q in self.queries]
        import numpy as np
        threshold = np.percentile(latencies, percentile)
        
        slow_queries = [q for q in self.queries if q['latency_ms'] > threshold]
        return sorted(slow_queries, key=lambda x: x['latency_ms'], reverse=True)
    
    def get_report(self) -> str:
        """Generate monitoring report"""
        latency_stats = self.get_latency_summary()
        quality_stats = self.get_quality_metrics()
        
        report = f"""
        === Retrieval Performance Report ===
        
        LATENCY METRICS:
        - P50: {latency_stats['p50']:.1f}ms
        - P95: {latency_stats['p95']:.1f}ms
        - P99: {latency_stats['p99']:.1f}ms
        - Mean: {latency_stats['mean']:.1f}ms
        
        QUALITY METRICS:
        - Total Queries: {quality_stats['total_queries']}
        - Queries with Results: {quality_stats['queries_with_results']}
        - Zero Result Rate: {quality_stats['zero_result_rate']:.2%}
        - Avg Results/Query: {quality_stats['avg_results_per_query']:.1f}
        
        LATENCY DISTRIBUTION:
        """
        
        for bucket, values in self.latency_buckets.items():
            report += f"\n        {bucket}: {len(values)} queries"
        
        return report

# Test
collector = RetrievalMetricsCollector()

# Simulate some queries
import numpy as np
for i in range(100):
    latency = np.random.lognormal(3.5, 1)  # Realistic latency distribution
    num_results = np.random.randint(0, 20)
    
    collector.record_query(
        query_id=f"q{i}",
        query_text=f"query {i}",
        latency_ms=latency,
        results=[{'doc_id': j} for j in range(num_results)]
    )

# Get report
print(collector.get_report())

# Identify slow queries
slow = collector.identify_slow_queries(p95=95)
print(f"\nTop slow queries:")
for q in slow[:3]:
    print(f"  {q['query_text']}: {q['latency_ms']:.1f}ms")

# Task: Add alerting for anomalies
# Task: Implement A/B testing metrics
# Task: Track user interactions
```

---

## Week 13-14: Advanced Topics

### 13.1 Personalization and Context in Retrieval

**What You'll Learn:**
- Personalized retrieval
- User context and intent signals
- Query reformulation for users
- Federated search
- Multi-language retrieval

**Personalization Approaches:**

```
1. HISTORY-BASED
   - Use past queries/clicks
   - Simple but effective
   - Privacy concerns

2. COLLABORATIVE FILTERING
   - Similar users like similar docs
   - Cold start problem
   - Scalability challenges

3. CONTENT-BASED
   - Use document features
   - User preference learning
   - Requires explicit feedback

4. HYBRID
   - Combine multiple signals
   - Learn to weight signals
   - More robust
```

**Learning Resources:**
1. **"Personalized Search"** - Stanford InfoLab Papers
   - https://infolab.stanford.edu/

2. **"Federated Search"** - Survey
   - Combining multiple search sources

**Hands-on Exercise:**
```python
# Exercise 13.1: Personalized retrieval

from typing import Dict, List, Set
import json

class PersonalizedRetriever:
    """Retrieval with personalization"""
    
    def __init__(self, base_retriever):
        self.base_retriever = base_retriever
        self.user_history = {}  # user_id -> clicked docs
        self.user_preferences = {}  # user_id -> {topic: score}
    
    def record_interaction(self, user_id: str, doc_id: str, 
                          interaction_type: str = 'click'):
        """Record user interaction"""
        if user_id not in self.user_history:
            self.user_history[user_id] = []
        
        self.user_history[user_id].append({
            'doc_id': doc_id,
            'type': interaction_type
        })
    
    def infer_user_preferences(self, user_id: str, 
                              doc_topics: Dict[str, List[str]]) -> Dict[str, float]:
        """Infer user preferences from history"""
        if user_id not in self.user_history:
            return {}
        
        topic_scores = {}
        history = self.user_history[user_id]
        
        for interaction in history:
            doc_id = interaction['doc_id']
            if doc_id in doc_topics:
                topics = doc_topics[doc_id]
                for topic in topics:
                    topic_scores[topic] = topic_scores.get(topic, 0) + 1
        
        # Normalize
        if topic_scores:
            total = sum(topic_scores.values())
            topic_scores = {t: s/total for t, s in topic_scores.items()}
        
        return topic_scores
    
    def personalize_results(self, user_id: str, results: List[dict],
                           doc_topics: Dict[str, List[str]],
                           personalization_weight: float = 0.3) -> List[dict]:
        """Rerank results based on user preferences"""
        
        # Get user preferences
        preferences = self.infer_user_preferences(user_id, doc_topics)
        
        # Rerank
        for result in results:
            doc_id = result['doc_id']
            
            # Base score
            base_score = result['score']
            
            # Personalization boost
            boost = 0
            if doc_id in doc_topics:
                for topic in doc_topics[doc_id]:
                    if topic in preferences:
                        boost += preferences[topic]
            
            # Combined score
            result['personalized_score'] = (
                (1 - personalization_weight) * base_score +
                personalization_weight * boost
            )
        
        # Re-sort
        results = sorted(results, 
                        key=lambda x: x['personalized_score'], 
                        reverse=True)
        
        return results
    
    def retrieve(self, user_id: str, query: str, 
                doc_topics: Dict[str, List[str]],
                personalize: bool = True, top_k: int = 10) -> List[dict]:
        """Retrieve with optional personalization"""
        
        # Base retrieval
        results = self.base_retriever.retrieve(query, top_k=top_k*2)
        
        # Personalize if enabled
        if personalize:
            results = self.personalize_results(user_id, results, doc_topics)
        
        return results[:top_k]

# Task: Implement diversity in personalized results
# Task: Handle cold start users
# Task: Implement fairness constraints
```

---

### 13.2 Handling Special Cases and Edge Cases

**What You'll Learn:**
- Handling rare/long-tail queries
- Zero-shot retrieval
- Cross-lingual retrieval
- Handling misspellings and typos
- Entity-centric retrieval

**Common Edge Cases:**

```
1. ZERO RESULTS
   - Problem: No documents match query
   - Solutions:
     a) Aggressive query expansion
     b) Fuzzy matching (typo correction)
     c) Semantic expansion with embeddings

2. AMBIGUOUS QUERIES
   - Problem: Multiple interpretations
   - Solutions:
     a) Multi-query approach
     b) Clarification prompts
     c) Context from user history

3. RARE/LONG-TAIL QUERIES
   - Problem: Few training examples
   - Solutions:
     a) Cross-domain transfer
     b) Knowledge graphs
     c) Few-shot learning

4. MULTILINGUAL
   - Problem: Queries in multiple languages
   - Solutions:
     a) Multilingual embeddings
     b) Cross-lingual retrieval
     c) Language detection + translation

5. ENTITY QUERIES
   - Problem: Find docs about specific entities
   - Solutions:
     a) Entity extraction
     b) Entity linking
     c) Knowledge graphs
```

**Learning Resources:**
1. **"Neural Ranking Models for Relation Extraction"** - Survey
   - Entity-centric retrieval

2. **"Cross-Lingual Information Retrieval"** - Comparative study
   - Multilingual retrieval approaches

**Hands-on Exercise:**
```python
# Exercise 13.2: Handle special cases

from difflib import SequenceMatcher
import editdistance

class RobustRetriever:
    """Handle edge cases in retrieval"""
    
    def __init__(self, base_retriever):
        self.base_retriever = base_retriever
    
    def correct_spelling(self, word: str, vocabulary: List[str],
                        max_distance: int = 2) -> str:
        """Correct misspelled words"""
        for vocab_word in vocabulary:
            dist = editdistance.eval(word, vocab_word)
            if dist <= max_distance:
                return vocab_word
        return word
    
    def correct_query(self, query: str, 
                     vocabulary: List[str]) -> str:
        """Correct query spelling"""
        words = query.split()
        corrected = [self.correct_spelling(w, vocabulary) for w in words]
        return " ".join(corrected)
    
    def handle_zero_results(self, query: str, 
                           retrieval_func, 
                           expansion_methods: List[str] = None) -> List[dict]:
        """Handle cases with zero results"""
        
        # Try base retrieval
        results = retrieval_func(query)
        if results:
            return results
        
        # Try corrections
        results = retrieval_func(self.correct_query(query, []))
        if results:
            return results
        
        # Try expansions
        if expansion_methods:
            for method in expansion_methods:
                if method == 'remove_rare':
                    # Remove rare words
                    query_words = query.split()
                    expanded = " ".join(query_words[:-1])
                    results = retrieval_func(expanded)
                    if results:
                        return results
        
        return []
    
    def detect_language(self, text: str) -> str:
        """Detect query language"""
        try:
            from langdetect import detect
            return detect(text)
        except:
            return 'en'  # Default to English
    
    def cross_lingual_retrieve(self, query: str, 
                              multilingual_retriever) -> List[dict]:
        """Retrieve across languages"""
        lang = self.detect_language(query)
        
        # For now, just pass to multilingual retriever
        results = multilingual_retriever.retrieve(query, lang=lang)
        
        return results
    
    def extract_entities(self, query: str) -> List[str]:
        """Extract entities from query"""
        # Simplified - would use NER in practice
        proper_nouns = [word for word in query.split() 
                       if word[0].isupper()]
        return proper_nouns
    
    def entity_focused_retrieve(self, query: str, 
                               entity_index) -> List[dict]:
        """Entity-focused retrieval"""
        entities = self.extract_entities(query)
        
        if not entities:
            # Fallback to regular retrieval
            return self.base_retriever.retrieve(query)
        
        # Find docs about extracted entities
        entity_docs = []
        for entity in entities:
            docs = entity_index.get(entity, [])
            entity_docs.extend(docs)
        
        return entity_docs

# Task: Implement fuzzy matching for typos
# Task: Add query clarification prompts
# Task: Implement knowledge graph-based retrieval
```

---

# PHASE 5: SPECIALIZATION (Weeks 17-20)

## Week 15-16: Fine-tuning Models for Retrieval

### 15.1 Training Retrievers on Custom Data

**What You'll Learn:**
- Preparing training data
- Fine-tuning bi-encoders
- Fine-tuning cross-encoders
- Transfer learning for retrieval
- Evaluating fine-tuned models

**Training Approaches:**

```
1. SUPERVISED FINE-TUNING
   - Requires labeled pairs (query, relevant_doc)
   - Works well with moderate data (1K-100K pairs)
   - Best results but requires effort

2. WEAK SUPERVISION
   - Use clicks/interactions
   - Scalable but noisier
   - Can lead to biased models

3. SELF-SUPERVISED
   - No manual labels needed
   - Works with raw text
   - Often weaker than supervised

4. CONTRASTIVE LEARNING
   - Learn from (positive, negative) pairs
   - Current state-of-the-art
   - Requires good negatives
```

**Learning Resources:**
1. **"Sentence-BERT: Fine-tuning Documentation"**
   - https://www.sbert.net/docs/training/overview.html

2. **"Contrastive Learning for All"** - SimCLR and variants
   - Self-supervised learning principles

3. **"Hard Negative Sampling"** - DPR paper
   - Important for contrastive training

**Hands-on Exercise:**
```python
# Exercise 15.1: Fine-tune SBERT for your domain

from sentence_transformers import SentenceTransformer, InputExample
from sentence_transformers.losses import CosineSimilarityLoss
from torch.utils.data import DataLoader
import pandas as pd

class RetrieverFinetuner:
    """Fine-tune retrieval models"""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.train_examples = []
    
    def prepare_training_data(self, query_doc_pairs: List[tuple],
                             labels: List[float]):
        """
        Prepare training data
        
        Args:
            query_doc_pairs: List of (query, document) tuples
            labels: Relevance scores (0-1 or 0-3)
        """
        self.train_examples = []
        
        for (query, doc), label in zip(query_doc_pairs, labels):
            example = InputExample(
                texts=[query, doc],
                label=float(label) / 3.0  # Normalize to 0-1
            )
            self.train_examples.append(example)
    
    def finetune(self, epochs: int = 1, batch_size: int = 16,
                warmup_steps: int = 100):
        """Fine-tune the model"""
        
        train_dataloader = DataLoader(
            self.train_examples,
            shuffle=True,
            batch_size=batch_size
        )
        
        train_loss = CosineSimilarityLoss(self.model)
        
        self.model.fit(
            train_dataloader,
            epochs=epochs,
            warmup_steps=warmup_steps,
            show_progress_bar=True
        )
    
    def evaluate(self, test_pairs: List[tuple], 
                expected_rankings: List[List[int]]) -> dict:
        """Evaluate fine-tuned model"""
        
        metrics = {
            'mrr': 0,
            'ndcg': 0,
            'recall_at_10': 0
        }
        
        # Implementation details
        # ...
        
        return metrics

# Example usage (requires your own data)
"""
# Load your training data
train_data = pd.read_csv('your_training_data.csv')

finetuner = RetrieverFinetuner('all-MiniLM-L6-v2')

query_doc_pairs = list(zip(train_data['query'], train_data['document']))
labels = train_data['relevance_score'].values

finetuner.prepare_training_data(query_doc_pairs, labels)
finetuner.finetune(epochs=3, batch_size=16)

# Evaluate
metrics = finetuner.evaluate(test_data, expected_rankings)
print(f"MRR: {metrics['mrr']:.3f}")
"""

# Task: Implement hard negative mining
# Task: Add in-batch negatives
# Task: Implement contrastive loss (SimCLR)
# Task: Create curriculum learning strategy
```

---

## Week 17-20: Capstone Project & Specialization

### Capstone Project: Build Production RAG Retrieval System

**Project Goals:**
- Implement complete retrieval pipeline
- Deploy to production
- Achieve specific performance targets
- Document and test thoroughly

**Project Phases:**

```
PHASE 1: DATA PREPARATION (Days 1-5)
- Collect/prepare documents
- Create evaluation dataset
- Establish baseline metrics

PHASE 2: BASELINE SYSTEM (Days 6-15)
- Implement BM25 retrieval
- Add simple embedding-based search
- Evaluate on test set
- Target: 50-60% Recall@10

PHASE 3: ADVANCED RETRIEVAL (Days 16-30)
- Implement dense + sparse fusion
- Add query expansion
- Add reranking
- Target: 75-85% Recall@10

PHASE 4: OPTIMIZATION (Days 31-35)
- Fine-tune on domain data
- Optimize latency
- Implement caching
- Target: <100ms latency, 80%+ Recall@10

PHASE 5: PRODUCTION (Days 36-40)
- Deploy system
- Add monitoring
- Set up evaluation pipeline
- Document system
```

**Learning Resources:**
1. **Open-source RAG Systems:**
   - LlamaIndex: https://docs.llamaindex.ai/
   - LangChain: https://docs.langchain.com/
   - Haystack: https://docs.haystack.deepset.ai/

2. **Benchmark Datasets:**
   - MS-MARCO: https://msmarco.z22.web.core.windows.net/
   - TREC-DL: https://trec.nist.gov/
   - NFCorpus: https://www.cl.uni-heidelberg.de/statnlp/nfcorpus/

**Project Template:**

```python
# capstone_retrieval_system.py

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional
import json
from pathlib import Path

@dataclass
class Document:
    id: str
    text: str
    metadata: dict

@dataclass
class RetrievalResult:
    doc_id: str
    score: float
    rank: int

class RetrievalSystem(ABC):
    """Base retrieval system interface"""
    
    @abstractmethod
    def add_documents(self, documents: List[Document]):
        pass
    
    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> List[RetrievalResult]:
        pass
    
    @abstractmethod
    def evaluate(self, test_queries: List[str], 
                ground_truth: dict) -> dict:
        pass
    
    @abstractmethod
    def save(self, path: str):
        pass
    
    @abstractmethod
    def load(self, path: str):
        pass

class ProductionRetriever(RetrievalSystem):
    """Your implementation combining all techniques"""
    
    def __init__(self):
        self.documents = []
        self.bm25_retriever = None
        self.dense_retriever = None
        self.reranker = None
        self.config = {}
    
    def add_documents(self, documents: List[Document]):
        """Add documents to system"""
        self.documents = documents
        # Index with all retrievers
    
    def retrieve(self, query: str, top_k: int) -> List[RetrievalResult]:
        """Main retrieval method"""
        # Implement your pipeline
        pass
    
    def evaluate(self, test_queries: List[str], 
                ground_truth: dict) -> dict:
        """Evaluate system performance"""
        # Implement evaluation
        pass
    
    def save(self, path: str):
        """Save system to disk"""
        pass
    
    def load(self, path: str):
        """Load system from disk"""
        pass

# Usage example
if __name__ == "__main__":
    # Load your data
    documents = []  # Load from your source
    
    # Create system
    system = ProductionRetriever()
    system.add_documents(documents)
    
    # Evaluate
    results = system.retrieve("your query", top_k=10)
    
    # Save
    system.save('./retrieval_system')
```

---

# INTERVIEW PREPARATION

## Common Technical Interview Questions

### Conceptual Questions

**1. "Explain the difference between dense and sparse retrieval"**

```
Answer Framework:
- Sparse (BM25):
  ✓ Exact term matching
  ✓ Fast, interpretable, stable
  ✗ No semantic understanding
  ✗ Fails on synonyms

- Dense (Embeddings):
  ✓ Semantic understanding
  ✓ Captures meaning
  ✗ Expensive to compute
  ✗ Can match irrelevant docs

- When to use:
  - Sparse: Technical docs, exact queries, budget limited
  - Dense: Semantic matching, synonyms, latency not critical
  - Hybrid: Best of both worlds

Trade-off: Semantic understanding vs latency/cost
```

**2. "How would you optimize retrieval latency?"**

```
Answer Framework:
1. Index optimization:
   - Use ANN instead of exact NN
   - Implement caching (query cache, doc cache)
   - Pre-compute embeddings

2. Pipeline optimization:
   - Use dense for initial retrieval (fast)
   - Rerank only top-100 with expensive cross-encoder
   - Avoid unnecessary computation stages

3. System-level:
   - Distributed retrieval
   - Load balancing
   - Query batching
   - GPU acceleration for embeddings

4. Monitoring:
   - Identify bottlenecks with timing
   - Profile each component
   - Track P50/P95/P99 latencies
```

**3. "How do you evaluate retrieval quality?"**

```
Answer Framework:
1. Metrics:
   - Recall@K: "Did we find the relevant doc?"
   - Precision@K: "Are the results relevant?"
   - MRR: "How early is the first relevant result?"
   - NDCG: "How good is the ranking order?"

2. Evaluation strategy:
   - Create test queries with ground truth
   - Compare against baseline
   - Use multiple metrics (not just one)
   - Segment by query difficulty

3. Important:
   - User satisfaction matters most
   - A/B testing with real users
   - Iterative improvement
```

**4. "How would you handle out-of-vocabulary or misspelled queries?"**

```
Answer Framework:
1. Spelling correction:
   - Levenshtein distance
   - Character-level embeddings
   - Pre-trained spell-check models

2. Query expansion:
   - Fuzzy matching
   - Synonym expansion
   - Phonetic matching (Soundex)

3. Robust embeddings:
   - Train on noisy data
   - Sub-word tokenization
   - Multilingual models

4. Fallback:
   - Progressive relaxation
   - Return partial matches
   - Ask user for clarification
```

**5. "How do you handle the cold start problem for new queries/users?"**

```
Answer Framework:
1. For new queries:
   - Aggressive query expansion
   - Use general pre-trained models
   - Fall back to popularity/default ranking

2. For new users:
   - No personalization initially
   - Content-based recommendations
   - Population-level statistics

3. Gradual improvement:
   - Collect user signals over time
   - Update user profile incrementally
   - Transfer learning from similar users

4. Hybrid approach:
   - Combine content and collaborative signals
   - Use context clues
   - Explore vs exploit tradeoff
```

### System Design Questions

**"Design a RAG retrieval system for a company with 1B documents"**

```
SOLUTION OUTLINE:

REQUIREMENTS:
- Functional: Retrieve top-k relevant docs for queries
- Non-functional: <200ms latency, 99.9% uptime, scalability

ARCHITECTURE:

  [User Query]
       ↓
  [Query Preprocessing]
       ↓
  [Query Router] ← determines if dense/sparse/both needed
       ↓
  ┌─────────────────────────────────────┐
  ├──[Dense Retrieval]──┐              │
  │   (GPU-accelerated)  │              │
  │   ├─ Embedding cache │              │
  │   ├─ FAISS/HNSW index│              │
  │   └─ Top 1000        │              │
  │                      ├─[Fusion]─────┤
  ├──[Sparse Retrieval]─┘              │
  │   (CPU)                             │
  │   ├─ Elasticsearch/Lucene           │
  │   └─ Top 1000                       │
  │                                     │
  └─────────────────────────────────────┘
                ↓
           [Metadata Filtering]
                ↓
           [Reranking]
           (Cross-encoder on top 100)
                ↓
           [Result Formatting]
                ↓
           [Caching]
                ↓
           [Response to User]

COMPONENTS:

1. Document Store:
   - Sharded across multiple nodes
   - Replicated for availability
   - Total: ~1TB uncompressed

2. Index:
   - Dense: HNSW (Qdrant/Weaviate)
   - Sparse: Elasticsearch shards
   - Both indexed in separate clusters

3. Embedding Store:
   - Pre-computed embeddings (768D)
   - ~750GB storage (compressed)
   - Cached in hot storage

4. Reranker:
   - Cross-encoder model
   - Only used for top 100
   - Adds ~50ms latency

5. Cache:
   - Query cache (hot queries)
   - Result cache (common queries)
   - Embedding cache (GPU memory)

SCALING:
- Horizontal: Shard documents across index nodes
- Vertical: GPU accelerate embedding lookup
- Distributed: Multi-region deployment

MONITORING:
- Query latency (P50/P95/P99)
- Index staleness
- Cache hit rates
- Recall @K on held-out test set

COST OPTIMIZATION:
- Compute embeddings offline
- Use smaller models if accuracy allows
- Cache extensively
- Batch expensive operations
```

---

## Practical Coding Challenges

**Challenge 1: Implement BM25 from Scratch**
- Time: 2-3 hours
- Implement tokenization, IDF, document length normalization
- Test on provided dataset
- Compare with rank_bm25 library

**Challenge 2: Build Dense Retriever**
- Time: 3-4 hours
- Load pre-trained embeddings
- Implement cosine similarity search
- Measure latency and recall
- Optimize with ANN

**Challenge 3: Hybrid Retrieval System**
- Time: 4-5 hours
- Combine BM25 + dense retrieval
- Implement RRF fusion
- Add reranking
- Evaluate on benchmark

**Challenge 4: Production Pipeline**
- Time: 6-8 hours
- End-to-end system with all components
- Caching, monitoring, error handling
- API interface
- Unit tests

---

## Behavioral Interview Tips

- **Explain your approach clearly**: Walk through your thinking
- **Ask clarifying questions**: Don't assume requirements
- **Start simple, then optimize**: Show iterative improvement
- **Discuss tradeoffs**: Latency vs accuracy, memory vs speed
- **Talk about real-world**: Consider deployment, maintenance
- **Show your debugging process**: How you identify issues

---

# RESOURCE INDEX

## Papers (Sorted by Phase)

### Foundation
- Robertson et al., "Okapi at TREC-3" (BM25)
- Page et al., "The Anatomy of a Large-Scale Hypertextual Web Search Engine"

### Dense Retrieval
- Karpukhin et al., "Dense Passage Retrieval for Open-Domain Question Answering" (DPR)
- Lee et al., "Latent Retrieval for Weakly Supervised Open Domain Question Answering" (ColBERT precursor)
- Reimers & Gupta, "Sentence-BERT" (SBERT)
- Ding et al., "CoCondenser: A Self-Supervised Dense Retriever" (SimANS)

### Reranking
- Nogueira & Cho, "Passage Re-ranking with BERT"
- Formal et al., "Rethinking Ranking with mBERT and ELECTRA"

### ANN/Indexing
- Malkov & Yashunin, "Efficient and Robust Approximate Nearest Neighbor Search" (HNSW)
- Johnson et al., "Billion-Scale Similarity Search with GPUs" (FAISS)
- Guo et al., "Accelerating Large-Scale Inference with Anisotropic Vector Quantization"

### Hybrid/Fusion
- Cormack et al., "Reciprocal Rank Fusion without Relevance"
- Ren et al., "Better Text Understanding through Image-to-Text Transfer" (multimodal)

### Evaluation
- Voorhees & Harman, "TREC: Experiment and Evaluation in Information Retrieval"
- Bendi et al., "BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation"

## Courses & Educational Resources

1. **Stanford CS276: Information Retrieval and Web Search**
   - YouTube, slides available
   - Covers theory and practice

2. **Stanford CS224N: NLP with Deep Learning**
   - Focus on word embeddings and transformers
   - YouTube available

3. **University of Massachusetts CIIR Courses**
   - Research in IR

4. **Hugging Face Course: NLP**
   - Practical transformer usage
   - https://huggingface.co/course/

## Books

1. **"Introduction to Information Retrieval"** (IIR)
   - Manning, Raghavan, Schütze
   - Free online

2. **"Learning to Rank for Information Retrieval"**
   - Tie-Yan Liu
   - https://www.microsoft.com/en-us/research/publication/learning-to-rank-from-pairwise-approach-to-listwise-approach/

3. **"Information Retrieval: Implementing and Evaluating Search Engines"**
   - Stefan Büttcher, Charles Clarke, Gordon Cormack

## Benchmark Datasets

- **MS-MARCO**: Large-scale QA and ranking
- **TREC-DL**: TREC Deep Learning
- **NFCorpus**: Nutrition and fitness domain
- **Natural Questions**: Real user questions
- **BEIR**: Diverse IR tasks

## Tools & Libraries

### Retrieval Frameworks
- **LlamaIndex** (https://www.llamaindex.ai/)
- **LangChain** (https://docs.langchain.com/)
- **Haystack** (https://docs.haystack.deepset.ai/)
- **Vespa** (https://vespa.ai/)

### Embedding Models
- **Sentence-Transformers** (https://www.sbert.net/)
- **Hugging Face Transformers**
- **E5 Models** (https://huggingface.co/spaces/mteb/leaderboard)
- **BGE Models** (https://huggingface.co/BAAI)

### Vector Databases
- **Weaviate** (https://weaviate.io/)
- **Qdrant** (https://qdrant.tech/)
- **Pinecone** (https://www.pinecone.io/)
- **Milvus** (https://milvus.io/)
- **FAISS** (https://github.com/facebookresearch/faiss)

### Search Engines
- **Elasticsearch** (https://www.elastic.co/)
- **Solr** (https://solr.apache.org/)

### Evaluation Tools
- **TREC-eval** (Official evaluation tool)
- **ranx** (Python ranking evaluation library)
- **pytrec_eval**

---

## Study Schedule Summary

```
PHASE 1: Weeks 1-3 (Foundations)
- Week 1: IR basics, similarity metrics
- Week 2: BM25, inverted indexes
- Week 3: Dense retrieval intro

PHASE 2: Weeks 4-7 (Core Methods)
- Week 4: Advanced embeddings, vector DBs
- Week 5: Hybrid retrieval, query expansion
- Week 6-7: Reranking & evaluation metrics

PHASE 3: Weeks 8-11 (Advanced)
- Week 8: ANN algorithms
- Week 9: Evaluation & datasets
- Week 10: Query analysis
- Week 11: Production systems

PHASE 4: Weeks 12-16 (Production)
- Week 12-13: End-to-end pipelines, monitoring
- Week 14-15: Fine-tuning, special cases
- Week 16: Project work

PHASE 5: Weeks 17-20 (Specialization)
- Complete capstone project
- Prepare interview answers
- Deep dive specialization topic
```

---

## Key Takeaways

### The 80/20 of Retrieval
- **80% of results** come from these components:
  1. Good embeddings (pre-trained models)
  2. Proper reranking (simple cross-encoder)
  3. Careful evaluation (right metrics)

- **20% of results** from advanced techniques:
  - Fine-tuning on domain data
  - Sophisticated fusion strategies
  - Advanced ranking signals

### Success Metrics
- ✓ Understand why you use each technique
- ✓ Know the tradeoffs (speed vs accuracy)
- ✓ Can implement basics from scratch
- ✓ Can optimize for your constraints
- ✓ Follow the evaluation discipline

### Continuous Learning
- Monitor papers on Arxiv (search: "information retrieval", "dense retrieval")
- Follow Hugging Face blog
- Participate in TREC/BEIR benchmarks
- Build systems and iterate

---

**Last Updated**: January 2025
**Difficulty Level**: Intermediate to Advanced
**Time Investment**: 20 weeks (full-time), or 40+ weeks (part-time)
**Expected Outcome**: Production-ready retrieval expertise
```
