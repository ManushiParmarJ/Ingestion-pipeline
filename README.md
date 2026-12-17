# Azure Document Vector Ingestion Pipeline

This project uploads a local text document to Azure Blob Storage, splits it into chunks, creates embeddings with Azure OpenAI, and stores the chunks and vectors in an Azure AI Search index.

## Mini Architecture

```mermaid
flowchart LR
    U[Local file] -->|Python CLI| P[rag.py]
    P -->|Upload| B[Azure Blob Storage]
    P -->|Text chunks| O[Azure OpenAI Embeddings]
    O -->|Vector values| P
    P -->|Create index and upload documents| S[Azure AI Search]

    subgraph Azure
        B
        O
        S
    end
```

## Processing Flow

1. Run `rag.py` with a blob container name and local file name or path.
2. The script loads Azure settings from `.env`.
3. It resolves the file from:
   - the current working directory
   - an absolute or relative path
   - the project directory
4. Azure Blob Storage creates the container if it does not exist and uploads the file.
5. The file is read as UTF-8 text and split into chunks.
6. The script creates a sample embedding to determine the embedding dimension.
7. It creates or reuses the Azure AI Search index and makes sure the configured vector field exists.
8. It creates an embedding for every text chunk.
9. The content, title, Blob source URL, and vector are uploaded to Azure AI Search.
10. The terminal prints a completion message after chunking and indexing finish.

## Document Chunking

The current implementation uses approximately 800 words per chunk with 120 words of overlap.

The last chunk may contain fewer words. For example:

```text
Chunk 1: Words 1-800
Chunk 2: Words 681-1480
Chunk 3: Remaining words
```

## Index Fields

The Azure AI Search index contains these fields:

| Field | Purpose |
|---|---|
| `id` | Safe document key |
| `title` | File name without its extension |
| `content` | Chunk text |
| `source` | URL of the source blob |
| `contentVector` | Vector embedding for the chunk |

The vector field name can be changed with `AZURE_SEARCH_VECTOR_FIELD`. Document IDs are sanitized because Azure AI Search keys cannot contain characters such as `.`.

## Project Files

- `rag.py`: CLI, Blob upload, chunking, embedding, and Azure AI Search indexing
- `.env`: Azure service configuration and credentials
- `requirements.txt`: Python dependencies
- `chat_log.txt`: Log output for script runs
- `damn.txt`, `stitch.txt`, or another local file: Source documents

## Prerequisites

- Windows with Python
- Azure Blob Storage account
- Azure OpenAI resource with an embedding deployment
- Azure AI Search service
- Azure AI Search index quota available for your index name

## Installation

Activate the existing virtual environment:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Environment Configuration

Create or update `.env` with your Azure resource values:

```dotenv
AZURE_OAI_ENDPOINT="https://<resource>.openai.azure.com/"
AZURE_OAI_KEY="<azure-openai-key>"
AZURE_OAI_API_VERSION="2024-10-21"
AZURE_OAI_DEPLOYMENT="gpt-5-mini"
AZURE_OAI_EMBEDDING_DEPLOYMENT="<embedding-deployment-name>"

AZURE_SEARCH_ENDPOINT="https://<search-service>.search.windows.net"
AZURE_SEARCH_KEY="<search-admin-key>"
AZURE_SEARCH_INDEX="<index-name>"
AZURE_SEARCH_VECTOR_FIELD="contentVector"

AZURE_STORAGE_CONNECTION_STRING="<blob-storage-connection-string>"
AZURE_BLOB_CONTAINER_NAME="documents"
```

Do not commit real keys or connection strings to source control.

If a key or connection string is already exposed in a committed or shared `.env` file, rotate it in the Azure portal and update `.env` with the replacement.

## Run the Ingestion Pipeline

```powershell
python rag.py --container scriptdata --file damn.txt
```

The container and file are both accepted as command-line arguments:

```text
--container  Target Azure Blob Storage container
--file       Local file name or path
```

If `--file` is omitted, the script prompts for the file name or path.

Example success output:

```text
Uploading 'damn.txt' to blob container 'scriptdata'...
Chunking completed: 1 chunks generated.
Indexed into Azure AI Search index 'rag-index-20260721150827'.
Process finished.
```

## Verifying the Result

1. Open the Azure Blob Storage account.
2. Select the target container and confirm the file is uploaded.
3. Open Azure AI Search.
4. Select the index named by `AZURE_SEARCH_INDEX`.
5. Run a search in Search Explorer.
6. Confirm records contain `id`, `title`, `content`, `source`, and `contentVector` fields.

## Supported Input

The current `read_text_content()` implementation reads plain text files using UTF-8 decoding. For PDF, DOCX, HTML, or binary document support, add a document parser and pass the extracted text into `chunk_text()`.

## Troubleshooting

### Missing required setting

Confirm that `.env` contains the Azure OpenAI, Azure AI Search, and Blob Storage values required by `load_config()`.

### Invalid document key

Document IDs are sanitized before upload. Avoid keeping unsupported characters in the generated key.

### Index quota exceeded

Azure AI Search subscriptions have a limit on the number of indexes. Reuse an existing index, delete unused indexes, or upgrade the service tier.

### Missing vector values

Confirm that:

- `AZURE_SEARCH_VECTOR_FIELD` matches the index vector field.
- The embedding deployment dimensions match the index vector dimension.
- The uploaded document contains text.
- The index field is defined as searchable and of vector collection type.

### Container or upload permission failure

Confirm that `AZURE_STORAGE_CONNECTION_STRING` is valid and that the storage account allows Blob upload permissions for the active account or key.
