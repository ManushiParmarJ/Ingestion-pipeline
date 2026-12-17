import argparse
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import AzureOpenAI
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SearchableField,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)
from azure.storage.blob import BlobServiceClient

LOG_FILE = os.path.join(os.path.dirname(__file__), "chat_log.txt")


class Tee:
    def __init__(self, stream, log_path):
        self.stream = stream
        self.log_path = log_path

    def write(self, data):
        if data:
            self.stream.write(data)
            self.stream.flush()
            with open(self.log_path, "a", encoding="utf-8") as log_file:
                log_file.write(data)

    def flush(self):
        self.stream.flush()


def write_log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a", encoding="utf-8") as log_file:
        log_file.write(f"[{timestamp}] {message}\n")    


def load_config():
    load_dotenv()

    config = {
        "azure_oai_endpoint": os.getenv("AZURE_OAI_ENDPOINT"),
        "azure_oai_key": os.getenv("AZURE_OAI_KEY"),
        "azure_oai_api_version": os.getenv("AZURE_OAI_API_VERSION", "2024-10-21"),
        "azure_oai_embedding_deployment": os.getenv("AZURE_OAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large"),
        "azure_search_endpoint": os.getenv("AZURE_SEARCH_ENDPOINT"),
        "azure_search_key": os.getenv("AZURE_SEARCH_KEY"),
        "azure_search_index": os.getenv("AZURE_SEARCH_INDEX"),
        "azure_search_vector_field": os.getenv("AZURE_SEARCH_VECTOR_FIELD", "contentVector"),
        "azure_storage_connection_string": os.getenv("AZURE_STORAGE_CONNECTION_STRING"),
        "azure_blob_container_name": os.getenv("AZURE_BLOB_CONTAINER_NAME", "documents"),
    }

    required = [
        "azure_oai_endpoint",
        "azure_oai_key",
        "azure_oai_embedding_deployment",
        "azure_search_endpoint",
        "azure_search_key",
        "azure_search_index",
    ]
    missing = [name for name in required if not config.get(name)]
    if missing:
        raise ValueError(f"Missing required settings: {', '.join(missing)}")

    return config


def create_embedding(client, text, deployment_name):
    response = client.embeddings.create(model=deployment_name, input=[text])
    return response.data[0].embedding


def resolve_input_file(file_name: str) -> Path:
    candidate_paths = [
        Path(file_name),
        Path.cwd() / file_name,
        Path(__file__).resolve().parent / file_name,
    ]
    for candidate in candidate_paths:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"Could not find '{file_name}'. Provide an absolute path or a file that exists in the workspace.")


def read_text_content(file_path: Path) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as handle:
        return handle.read()


def update_env_index(index_name: str) -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.exists():
        return

    content = env_path.read_text(encoding="utf-8")
    new_line = f'AZURE_SEARCH_INDEX="{index_name}"'
    pattern = r'^AZURE_SEARCH_INDEX=.*$'
    if re.search(pattern, content, re.MULTILINE):
        updated = re.sub(pattern, new_line, content, count=1, flags=re.MULTILINE)
    else:
        updated = content.rstrip() + f"\n{new_line}\n"

    env_path.write_text(updated, encoding="utf-8")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    if not text.strip():
        return []

    words = re.split(r"\s+", text.strip())
    chunks: List[str] = []
    start = 0

    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
        start = max(0, end - overlap)

    return chunks


def build_search_index(index_name: str, embedding_dimensions: int, vector_field_name: str) -> SearchIndex:
    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="hnsw-config")],
        profiles=[VectorSearchProfile(name="vector-profile", algorithm_configuration_name="hnsw-config")],
    )

    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SearchableField(name="title", type=SearchFieldDataType.String, searchable=True, filterable=True),
        SearchableField(name="content", type=SearchFieldDataType.String, searchable=True),
        SearchableField(name="source", type=SearchFieldDataType.String, filterable=True),
        SearchField(
            name=vector_field_name,
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=embedding_dimensions,
            vector_search_profile_name="vector-profile",
        ),
    ]

    return SearchIndex(name=index_name, fields=fields, vector_search=vector_search)


def ensure_search_index(index_client, index_name: str, embedding_dimensions: int, vector_field_name: str) -> None:
    try:
        existing_index = index_client.get_index(index_name)
        has_vector_field = any(field.name == vector_field_name for field in existing_index.fields)
        if has_vector_field:
            return
    except Exception:
        existing_index = None

    try:
        index_client.delete_index(index_name)
    except Exception:
        pass

    index_client.create_or_update_index(build_search_index(index_name, embedding_dimensions, vector_field_name))


def ingest_document(config: Dict[str, Any], container_name: str, file_name: str) -> str:
    if not config.get("azure_storage_connection_string"):
        raise ValueError("AZURE_STORAGE_CONNECTION_STRING is required for ingestion.")

    file_path = resolve_input_file(file_name)
    print(f"Uploading '{file_path.name}' to blob container '{container_name}'...")

    blob_service_client = BlobServiceClient.from_connection_string(config["azure_storage_connection_string"])
    container_client = blob_service_client.get_container_client(container_name)
    try:
        container_client.create_container()
    except Exception:
        pass

    blob_name = file_path.name
    with open(file_path, "rb") as handle:
        container_client.upload_blob(name=blob_name, data=handle, overwrite=True)

    openai_client = AzureOpenAI(
        api_key=config["azure_oai_key"],
        azure_endpoint=config["azure_oai_endpoint"],
        api_version=config["azure_oai_api_version"],
    )

    text = read_text_content(file_path)
    chunks = chunk_text(text)
    if not chunks:
        raise ValueError("The selected file did not produce any text chunks for indexing.")

    sample_embedding = create_embedding(openai_client, chunks[0], config["azure_oai_embedding_deployment"])
    embedding_dimensions = len(sample_embedding)

    index_name = config["azure_search_index"] or "rag-index"

    index_client = SearchIndexClient(
        endpoint=config["azure_search_endpoint"],
        credential=AzureKeyCredential(config["azure_search_key"]),
    )
    ensure_search_index(
        index_client=index_client,
        index_name=index_name,
        embedding_dimensions=embedding_dimensions,
        vector_field_name=config.get("azure_search_vector_field") or "contentVector",
    )

    search_client = SearchClient(
        endpoint=config["azure_search_endpoint"],
        index_name=index_name,
        credential=AzureKeyCredential(config["azure_search_key"]),
    )

    documents: List[Dict[str, Any]] = []
    safe_blob_name = re.sub(r"[^A-Za-z0-9_-]", "_", file_path.stem)
    for index, chunk in enumerate(chunks):
        embedding = [float(value) for value in create_embedding(openai_client, chunk, config["azure_oai_embedding_deployment"])]
        documents.append(
            {
                "id": f"{safe_blob_name}_{index}",
                "title": file_path.stem,
                "content": chunk,
                "source": f"https://{blob_service_client.account_name}.blob.core.windows.net/{container_name}/{blob_name}" if blob_service_client.account_name else f"{container_name}/{blob_name}",
                config.get("azure_search_vector_field") or "contentVector": embedding,
            }
        )

    search_client.upload_documents(documents=documents)

    update_env_index(index_name)

    print(f"Chunking completed: {len(chunks)} chunks generated.")
    print(f"Indexed into Azure AI Search index '{index_name}'.")
    print("Process finished.")
    return index_name


def main():
    try:
        sys.stdout = Tee(sys.stdout, LOG_FILE)
        sys.stderr = Tee(sys.stderr, LOG_FILE)

        parser = argparse.ArgumentParser(description="Upload a file to Azure Blob Storage and index it into Azure AI Search")
        parser.add_argument("--container", default=None, help="Blob container name for ingestion")
        parser.add_argument("--file", default=None, help="Local file name or path to upload for ingestion")
        args = parser.parse_args()

        config = load_config()
        container_name = args.container or config.get("azure_blob_container_name") or "documents"
        file_name = args.file or input("Enter the file name or path to upload: ").strip()
        ingest_document(config, container_name, file_name)

    except Exception as ex:
        write_log(f"Error: {ex}")
        print(f"An error occurred: {ex}")


if __name__ == "__main__":
    main()

