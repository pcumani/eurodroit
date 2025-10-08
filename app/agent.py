import os
import re
import logging
import yaml
from typing import Union
from datetime import datetime
from dotenv import load_dotenv

from llama_index.core import VectorStoreIndex

# Import our custom tools from their modules
from dataset_loader import DatasetLoader

logging.basicConfig(level=logging.INFO)

load_dotenv()

# Database connection string postgresql://USER:PASSWORD@EXTERNAL_HOST:PORT/DATABASE
try:
    DATABASE_URL = os.environ["DATABASE_URL"]
except KeyError:
    # default to a local database if not set
    DATABASE_URL = (
        "postgresql://eurodroit:eurodroit@localhost:5432/postgres?sslmode=disable"
    )


class FinalAgent:

    def __init__(
        self,
        model_type: str = "GOOGLE",
        system_prompt_path: str = "system_prompt.yaml",
    ):
        """
        Args: model_type "GOOGLE" or "HUGGINGFACE" or "OLLAMA"
        """
        with open(system_prompt_path, "r") as stream:
            self.system_prompt = yaml.safe_load(stream)

        self.model_type = model_type

        datasetloader = DatasetLoader()

        self.embed_model = datasetloader.embed_model
        self.vector_store = datasetloader.vector_store
        datasetloader.store_dataset()
        self.create_model(
            model_type, system_prompt=self.system_prompt
        )

    def create_model(
        self,
        model_type: str,
        system_prompt: Union[str, dict, None] = None,
    ):
        """Create the LLM model of the agent.
        Args:
            model_type (str): The type of model to use, e.g., "GOOGLE", "HUGGINGFACE", "OLLAMA".
            system_prompt (Union[str, dict, None]): The system prompt to use for the agent.
            use_memory (bool): Whether to use memory for the agent. It needs a running Postgres database.
        Returns:
            CompiledStateGraph: The compiled state graph of the agent.
        """
        if system_prompt is None:
            system_prompt = self.system_prompt

        model_type = model_type.upper().replace(" ", "")
        if model_type not in ["GOOGLE", "OLLAMA"]:
            raise ValueError(
                f"Unsupported model type: {model_type}. Supported types are: GOOGLE, OLLAMA."
            )

        self.model_type = model_type

        if model_type == "OLLAMA":
            from llama_index.llms.ollama import Ollama
            chat = Ollama(model="qwen3:8b", request_timeout=60.0)
        elif model_type == "GOOGLE":
            from llama_index.llms.google_genai import GoogleGenAI

            chat = GoogleGenAI(model="gemini-2.5-flash")

        index = VectorStoreIndex.from_vector_store(
            self.vector_store, embed_model=self.embed_model
        )

        self.agent = index.as_query_engine(
            llm=chat,
            response_mode="tree_summarize",
        )
        logging.info(f"{datetime.now()} -  Agent from {model_type} initialized.")

    def __call__(
        self,
        question: str,
        thread_id: str = "1",
        user_id: str = "user_0",
    ) -> str:
        """Invoke the agent with a question and an optional attached file.

        Args:
            question (str): The question to ask the agent.
            attached_file (dict): A dictionary of thet attached file with keys 'name', 'content', and 'path'.
                - 'name': The name of the attached file.
                - 'content': The content of the attached file as bytes.
                - 'path': Optional, The path to the attached file.
            recursion_limit (int): The recursion limit for the agent. Default is -1, which means no limit.
            thread_id (str): The thread ID for the conversation. Default is '1'.
            user_id (str): The user ID for the conversation. Default is 'user_0'.
        """
        start_time = datetime.now()
        response = self.agent.query(question)
        logging.info(
            f"{datetime.now()} - Model responded in {(datetime.now()-start_time)} {response.metadata}"
        )
        return response
