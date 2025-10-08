import os
import re
import logging
from urllib.parse import urlparse
from datetime import datetime
from pathlib import Path

import psycopg
from llama_index.core.ingestion import IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter

from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.postgres import PGVectorStore

from llama_index.readers.json import JSONReader

logging.basicConfig(level=logging.INFO)


# Database connection string postgresql://USER:PASSWORD@EXTERNAL_HOST:PORT/DATABASE
try:
    DATABASE_URL = os.environ["DATABASE_URL"]
except KeyError:
    # default to a local database if not set
    DATABASE_URL = "postgresql://eurodroit:eurodroit@localhost:5432/vector_db"


class DatasetLoader:

    def __init__(
        self, data_path: str = None, embedding_model: str = "Qwen/Qwen3-Embedding-0.6B"
    ):
        self.data_path = (
            str(os.path.join(Path(__file__).parent.parent, "data", "eurlex_fr.jsonl"))
            if data_path is None
            else data_path
        )
        self.embed_model = HuggingFaceEmbedding(model_name=embedding_model)
        self.create_database(
            database_url="/".join(DATABASE_URL.split("/")[:-1]),
            database_name=DATABASE_URL.split("/")[-1],
        )
        parsed = urlparse(DATABASE_URL)
        self.vector_store = PGVectorStore.from_params(
            host=parsed.hostname,
            port=parsed.port or 5432,
            user=parsed.username,
            password=parsed.password,
            database=parsed.path.lstrip("/"),
            embed_dim=1024,
            hnsw_kwargs={
                "hnsw_m": 16,
                "hnsw_ef_construction": 64,
                "hnsw_ef_search": 40,
                "hnsw_dist_method": "vector_cosine_ops",
            },
        )

    @staticmethod
    def create_database(database_url: str, database_name: str):
        """_summary_

        Args:
            database_url (str): _description_
            database_name (str): _description_
        """        
        # postgresql+psycopg is SQLAlchemy’s dialect string, psycopg  expects either a DSN/plain URL without the dialect prefix.
        database_url = re.sub(r"\+[a-z]+", "", database_url)

        """Create a new PostgreSQL database if it doesn't exist."""
        try:
            # Connect to the default database to create a new one
            with psycopg.connect(database_url) as conn:
                conn.autocommit = True
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT 1 FROM pg_database WHERE datname='{database_name}'"
                    )
                    exists = cur.fetchone()
                    if not exists:
                        cur.execute(f"CREATE DATABASE {database_name}")
                        logging.info(
                            f"{datetime.now()} - Database '{database_name}' created successfully."
                        )
                    else:
                        logging.info(
                            f"{datetime.now()} - Database '{database_name}' already exists."
                        )
        except Exception as e:
            logging.error(
                f"{datetime.now()} - Error creating database '{database_name}': {e}"
            )
            raise

    def store_dataset(self, data_path=None):

        # Initialize JSONReader
        reader = JSONReader(
            # The number of levels to go back in the JSON tree. Set to 0 to traverse all levels. Default is None.
            levels_back=0,
            # If True, indicates that the file is in JSONL (JSON Lines) format. Default is False.
            is_jsonl=True,
        )
        data_path = self.data_path if data_path is None else data_path

        documents = reader.load_data(input_file=data_path, extra_info={})
        logging.info(
            f"{datetime.now()} - Adding {len(documents)} documents {[x.text for x in documents]}"
        )
        # create the pipeline with transformations
        pipeline = IngestionPipeline(
            transformations=[
                SentenceSplitter(chunk_size=1024, chunk_overlap=25),
                self.embed_model,
            ],
            vector_store=self.vector_store,
        )

        pipeline.run(documents=documents, show_progress=True)
        logging.info(f"{datetime.now()} - Finished adding documents")
