import os
from dotenv import load_dotenv

load_dotenv()

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
MODEL_NAME = "qwen-plus"

MAX_TURNS = 5
INPUT_PRICE_PER_1M = 0.8
OUTPUT_PRICE_PER_1M = 2.0

