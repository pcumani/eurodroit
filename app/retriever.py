import os
import logging
from pathlib import Path
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import text

from datetime import datetime
logging.basicConfig(level=logging.INFO)

# Database connection string postgresql://USER:PASSWORD@EXTERNAL_HOST:PORT/DATABASE
try:
    DATABASE_URL = os.environ["DATABASE_URL"]
except KeyError:
    # default to a local database if not set
    DATABASE_URL = "postgresql+psycopg://cucinabot:cucinabot@localhost:5432/postgres?sslmode=disable"


def collection_filled(vector_store, collection_name: str) -> bool:
    """ Check if collection has already 
    """
    with vector_store._engine.begin() as conn:
        # Check if collection exists
        result = conn.execute(
            text("SELECT uuid FROM langchain_pg_collection WHERE name = :name"),
            {"name": collection_name}
        ).first()
        if not result:
            return False
        collection_id = result[0]
        # Count embeddings for that collection
        count = conn.execute(
            text("SELECT COUNT(*) FROM langchain_pg_embedding WHERE collection_id = :cid"),
            {"cid": collection_id}
        ).scalar()
        return count > 0


embeddings = HuggingFaceEmbeddings(model_name="intfloat/multilingual-e5-base")

vector_store = PGVector(embeddings=embeddings, collection_name='recipes_docs', 
                        connection=DATABASE_URL)

# Load the dataset
if not collection_filled(vector_store, 'recipes_docs'):
    import pandas as pd
    from cucinabot.dataframe_loader import DataFrameLoader
    logging.info(f'{datetime.now()} - Creating vector database...')
    data_path = str(os.path.join(Path(__file__).parent.parent,  "data", "Recipe_Dataset_Cleaned.csv"))

    df = pd.read_csv(data_path, header=0, names=['index', 'Title', 'Instructions', 'Ingredients'])
    docs = DataFrameLoader(data_frame=df, page_content_column=['Title', 'Ingredients', 'Instructions']).load()
    # We do a first split on characters to split longer documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000, chunk_overlap=200, add_start_index=True
    )
    all_splits = text_splitter.split_documents(docs)
    logging.info(f'{datetime.now()} - Adding {len(all_splits)} documents...')
    # Batching to avoid 65535 max from Postgres
    embedding_dim = 768  # multilingual-e5-base
    MAX_DOCS_PER_BATCH = 65000 // embedding_dim  # ~84

    BATCH_SIZE = min(85, MAX_DOCS_PER_BATCH)  # stay safe
    for i in range(0, len(all_splits), BATCH_SIZE):
        vector_store.add_documents(all_splits[i:i+BATCH_SIZE], ids=[f'{doc.metadata["index"]}_{doc.metadata["start_index"]}' for doc in all_splits[i:i+BATCH_SIZE]])

    logging.info(f'{datetime.now()} - Done adding documents...')
else:
    logging.info(f'{datetime.now()} - Vector database already created')

@tool
def recipes_info_tool(query: str) -> str:
    """Retrieves detailed recipes from a local Epicurious database, based on ingredients or title.
    
    Args:
        query (str): A query string containing ingredients or recipe title.
                     A '-' character can be used to not include certain ingredients, these needs to be added at the end of the query.
                     e.g., "chicken, garlic, -onion -chickpeas" to find recipes with chicken and garlic but without onion or chickpeas.
    Returns:
        str: A string containing the recipe information for at max 3 recipes."""
    logging.info(f"{datetime.now()} - Extracting recipe information for query: {query}")
    if '-' in query:
        ingredients = [ing.strip() for ing in query.split('-')]
        exclude_ings = ingredients[1:] 
        query = ingredients[0]  
    else:
        exclude_ings = []
    results = vector_store.similarity_search(query, k=4)
    if results:
        if len(exclude_ings) > 0:
            filtered_results = []
            exluded_results = []
            for doc in results:
                if not any(ex_ing.lower() in doc.page_content.lower() for ex_ing in exclude_ings):
                    filtered_results.append(doc)
                elif len(exluded_results) < 3:
                    exluded_results.append(doc)
            
            logging.info(f"{datetime.now()} - Found {len(results)} matching recipes, {len(filtered_results)} after exclusion: {[doc.page_content + ' ****************** ' for doc in results[:3]]} === {[doc.metadata for doc in results[:3]]}")
            if len(filtered_results) < 3:
                recipes = "\n\n---\n\n".join([doc.page_content for doc in filtered_results]) + "\n\n---\n\n" if len(filtered_results) > 0 else ""
                recipes += "ALL THE FOLLOWING RECIPES CONTAIN AN EXCLUDED INGREDIENTS\n\n" + \
                    "\n\n---\n\n".join([doc.page_content for doc in exluded_results[:3-len(filtered_results)]])
                return recipes
            else:
                return "\n\n---\n\n".join([doc.page_content for doc in filtered_results[:3]])

        else:
            logging.info(f"{datetime.now()} - \tFound {len(results)} matching recipes: {[doc.page_content.split('\n')[0] for doc in results[:3]]}")
            return "\n\n---\n\n".join([doc.page_content for doc in results[:3]])
    else:
        logging.info(f"{datetime.now()} - \tNo matching recipe found.")
        return "No matching recipe found."