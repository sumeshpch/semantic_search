# Semantic Search Engine

A lightweight semantic search implementation using sentence transformers and nearest neighbor search. This project demonstrates how to find similar documents based on meaning rather than exact keyword matching.

## Features

- 🔍 **Semantic Search**: Find documents by meaning, not just keywords
- ⚡ **Fast & Lightweight**: Uses the efficient `all-MiniLM-L6-v2` model (~80MB)
- 💾 **Persistent Index**: Save and load embeddings to avoid recomputation
- 🎯 **Cosine Similarity**: Uses cosine distance for accurate semantic matching
- 🐍 **Simple Python**: Clean, well-documented code

## How It Works

1. **Embedding**: Converts text documents into numerical vectors (embeddings) using a pre-trained sentence transformer model
2. **Indexing**: Builds a nearest neighbor index using cosine distance for efficient similarity search
3. **Searching**: Converts queries to embeddings and finds the most similar documents in vector space

## Requirements

- Python 3.11 or 3.12 (Python 3.13 not yet supported by PyTorch)
- Dependencies listed in `requirements.txt`

## Installation

### 1. Clone or Download the Project

```bash
cd /path/to/semantic_search
```

### 2. Set Up Virtual Environment (Recommended)

```bash
# Create virtual environment
python3.11 -m venv venv

# Activate virtual environment
source venv/bin/activate  # On macOS/Linux
# or
venv\Scripts\activate  # On Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note**: First run will download the `all-MiniLM-L6-v2` model (~80MB) from HuggingFace.

## Usage

### Basic Usage

Simply run the main script:

```bash
python main.py
```

This will:
1. Load the embedding model
2. Embed the sample corpus
3. Build a nearest neighbor index
4. Run example queries
5. Save the index for future use

### Example Output

```
Loading embedding model: all-MiniLM-L6-v2
Embedding corpus...
Building nearest-neighbors index...
Saved index -> nn_index.pkl, embeddings -> embeddings.npy, docs -> docs.pkl

Query: How do I use embeddings for search?
  - Integrating OpenAI embeddings with a vector DB (similarity=0.612, distance=0.388)
  - Creating a RAG pipeline using embeddings and a retriever (similarity=0.598, distance=0.402)
  - A quick intro to vector similarity search with FAISS (similarity=0.521, distance=0.479)

Query: Magento checkout debugging tips
  - Troubleshooting checkout issues in Magento 2 (similarity=0.743, distance=0.257)
  ...
```

### Customizing the Corpus

Edit the `DOCUMENTS` list in `main.py`:

```python
DOCUMENTS = [
    "Your first document here",
    "Your second document here",
    # Add more documents...
]
```

### Using Your Own Queries

Modify the `queries` list in the `main()` function:

```python
queries = [
    "Your custom query 1",
    "Your custom query 2",
]
```

## Project Structure

```
semantic_search/
├── main.py              # Main script with all functionality
├── requirements.txt     # Python dependencies
├── .python-version      # Recommended Python version
├── .gitignore          # Git ignore rules
├── README.md           # This file
├── venv/               # Virtual environment (not tracked)
└── Generated files:
    ├── nn_index.pkl    # Saved nearest neighbor index
    ├── embeddings.npy  # Saved document embeddings
    └── docs.pkl        # Saved document list
```

## Configuration

Edit the configuration section in `main.py`:

```python
EMBED_MODEL = "all-MiniLM-L6-v2"   # Change to use different models
INDEX_FILE = "nn_index.pkl"         # Path to save index
EMB_FILE = "embeddings.npy"         # Path to save embeddings
DOCS_FILE = "docs.pkl"              # Path to save documents
```

### Alternative Models

You can use different sentence-transformer models:

- `all-MiniLM-L6-v2` - Fast, lightweight (default)
- `all-mpnet-base-v2` - Higher quality, slower
- `paraphrase-multilingual-MiniLM-L12-v2` - Multilingual support

[Browse all models on HuggingFace](https://huggingface.co/models?library=sentence-transformers)

## API Reference

### Key Functions

#### `embed_texts(model, texts)`
Converts a list of texts into embeddings.

**Parameters:**
- `model`: SentenceTransformer model instance
- `texts`: List of strings to embed

**Returns:** NumPy array of shape (n_texts, embedding_dim)

#### `build_nn_index(embeddings, n_neighbors)`
Builds a nearest neighbor index for similarity search.

**Parameters:**
- `embeddings`: NumPy array of embeddings
- `n_neighbors`: Number of neighbors to consider

**Returns:** NearestNeighbors sklearn object

#### `semantic_search(model, nn, docs, query, top_k)`
Searches for similar documents.

**Parameters:**
- `model`: SentenceTransformer model
- `nn`: NearestNeighbors index
- `docs`: List of document strings
- `query`: Search query string
- `top_k`: Number of results to return

**Returns:** List of (document, distance) tuples

## Troubleshooting

### Python Version Issues

If you get PyTorch installation errors, ensure you're using Python 3.11 or 3.12:

```bash
python3 --version
```

### Permission Errors

If you get cache permission errors:

```bash
sudo chown -R $USER:staff ~/.cache
```

### NumPy Version Conflicts

If you get NumPy errors, ensure you're using NumPy 1.x:

```bash
pip install "numpy<2"
```

## Performance Tips

- **For larger corpora**: Consider using FAISS instead of sklearn's NearestNeighbors
- **For production**: Use a vector database like Pinecone, Weaviate, or Milvus
- **For better quality**: Try the `all-mpnet-base-v2` model (slower but more accurate)

## Use Cases

- 📚 Document retrieval systems
- 🔎 FAQ matching
- 💬 Chatbot knowledge bases
- 📝 Content recommendation
- 🎯 Duplicate detection
- 🔗 Related article suggestions

## License

MIT License - Feel free to use this code for your projects!

## Contributing

Contributions are welcome! Feel free to submit issues or pull requests.

## Acknowledgments

- [Sentence Transformers](https://www.sbert.net/) - Pre-trained embedding models
- [HuggingFace](https://huggingface.co/) - Model hosting and transformers library
- [scikit-learn](https://scikit-learn.org/) - Nearest neighbor implementation

---

**Happy Searching! 🚀**

