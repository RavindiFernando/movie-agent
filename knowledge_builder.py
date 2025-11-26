import pandas as pd
from langchain_community.vectorstores import Chroma
from langchain_openai import AzureOpenAIEmbeddings
from dotenv import load_dotenv
import os
from tqdm import tqdm
from datasets import load_dataset
from langchain_core.documents import Document

load_dotenv()

AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION")
AZURE_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")

CHROMA_DB_PATH = "./chroma_db"
COLLECTION_NAME = "netflix_movies"

def load_dataset_from_huggingface():
    print("Loading Netflix dataset from Hugging Face...")
    
    try:
        dataset = load_dataset("hugginglearners/netflix-shows", split="train")
        
        df = dataset.to_pandas()
        
        print(f"Loaded {len(df)} titles from Hugging Face")
        print(f"Columns: {list(df.columns)}")
        
        return df
    
    except Exception as e:
        print(f"Error loading from Hugging Face: {str(e)}")
        return None

def prepare_data(df):
    print("\n Preparing data...")
    
    df = df.dropna(subset=['description', 'title'])
    print(f" Processing {len(df)} valid records...")
    
    documents = []
    
    for index, row in tqdm(df.iterrows(), total=len(df), desc="Preparing documents"):
        # Create a rich description
        full_description = f"{row['title']} ({row['type']}, {row['listed_in']}). {row['description']}"
        
        # Create LangChain Document with content and metadata
        doc = Document(
            page_content=full_description,
            metadata={
                'title': str(row['title']),
                'type': str(row['type']),
                'release_year': str(row.get('release_year', 'Unknown')),
                'rating': str(row.get('rating', 'Not Rated')),
                'listed_in': str(row.get('listed_in', '')),
                'country': str(row.get('country', 'Unknown')),
                'doc_id': f"title_{index}"
            }
        )
        documents.append(doc)
    
    print(f" Prepared {len(documents)} documents for ingestion")
    return documents

def create_vector_database(documents):
    print("\n Creating vector database with Azure OpenAI...")
    import time
    start_time = time.time()
    
    # Set up Azure OpenAI embeddings
    embeddings = AzureOpenAIEmbeddings(
        azure_deployment=AZURE_EMBEDDING_DEPLOYMENT,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_key=AZURE_OPENAI_API_KEY,
        api_version=AZURE_OPENAI_API_VERSION
    )
    
    # Delete existing database if it exists
    import shutil
    if os.path.exists(CHROMA_DB_PATH):
        shutil.rmtree(CHROMA_DB_PATH)
        print("  Deleted existing database")
    
    print(f" Processing {len(documents)} documents in batches...")
    
    # Process in smaller batches to show progress
    batch_size = 50
    total_batches = (len(documents) + batch_size - 1) // batch_size
    
    # Create empty vectorstore first
    print(f" Creating vectorstore with batch 1/{total_batches}...")
    first_batch = documents[:batch_size]
    
    batch_start = time.time()
    vectorstore = Chroma.from_documents(
        documents=first_batch,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH,
        collection_name=COLLECTION_NAME
    )
    batch_time = time.time() - batch_start
    print(f"   Batch 1 completed in {batch_time:.2f}s ({len(first_batch)} docs)")
    
    # Add remaining documents in batches
    for i in range(1, total_batches):
        batch_start = time.time()
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(documents))
        batch_docs = documents[start_idx:end_idx]
        
        print(f" Adding batch {i+1}/{total_batches}... (docs {start_idx+1}-{end_idx})")
        
        vectorstore.add_documents(batch_docs)
        
        batch_time = time.time() - batch_start
        elapsed_total = time.time() - start_time
        docs_processed = end_idx
        docs_per_sec = docs_processed / elapsed_total
        estimated_remaining = (len(documents) - docs_processed) / docs_per_sec if docs_per_sec > 0 else 0
        
        print(f"   Batch {i+1} completed in {batch_time:.2f}s ({len(batch_docs)} docs)")
        print(f"   Progress: {docs_processed}/{len(documents)} ({docs_processed/len(documents)*100:.1f}%)")
        print(f"   Speed: {docs_per_sec:.1f} docs/sec, Est. remaining: {estimated_remaining:.1f}s")
    
    # Persist the vectorstore
    print(" Persisting vectorstore...")
    vectorstore.persist()
    
    total_time = time.time() - start_time
    print(f"\n Successfully created vector database at: {CHROMA_DB_PATH}")
    print(f" Total documents indexed: {len(documents)}")
    print(f" Total time: {total_time:.2f}s ({len(documents)/total_time:.1f} docs/sec)")
    return vectorstore

def main():
    print(" MOVIE KNOWLEDGE BASE BUILDER")
    print("="*40)
    
    df = load_dataset_from_huggingface()
    if df is None:
        return
    
    documents = prepare_data(df)
    
    vectorstore = create_vector_database(documents)
    
    print(" SETUP COMPLETE!")

if __name__ == "__main__":
    main()