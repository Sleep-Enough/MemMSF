import os
from pathlib import Path
from dotenv import load_dotenv


class Config:
    _instance = None
    _loaded = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if not Config._loaded:
            self._load_config()
            Config._loaded = True

    @classmethod
    def reset(cls):
        """重置配置单例（用于测试）"""
        cls._instance = None
        cls._loaded = False

    def _load_config(self):
        env_path = Path(__file__).parent / ".env"
        if env_path.exists():
            load_dotenv(env_path)
        else:
            print(f"Warning: .env file not found at {env_path}")

        self.DB_STOPWORDS_PATH = os.getenv(
            "DB_STOPWORDS_PATH",
            "/root/autodl-tmp/Memory/MemMSF-V2/src/modular/database/哈工大停用词表.txt"
        )
        self.DB_BGE_MODEL_PATH = os.getenv(
            "DB_BGE_MODEL_PATH",
            "/root/autodl-tmp/modelscope/models/BAAI/bge-m3"
        )
        self.DB_RETRIEVAL_TOP_K = int(os.getenv("DB_RETRIEVAL_TOP_K", "10"))
        weights_str = os.getenv("DB_RETRIEVAL_WEIGHTS", "0.4,0.3,0.3")
        self.DB_RETRIEVAL_WEIGHTS = tuple(float(w.strip()) for w in weights_str.split(','))
        self.DB_CLUSTER_THRESHOLD = float(os.getenv("DB_CLUSTER_THRESHOLD", "0.7"))
        self.DB_DATA_BASE_PATH = os.getenv("DB_DATA_BASE_PATH", "./data")
        self.DB_MAX_KEYWORDS = int(os.getenv("DB_MAX_KEYWORDS", "10"))
        self.DB_VECTOR_DIMENSION = int(os.getenv("DB_VECTOR_DIMENSION", "1024"))

        self.USER_DATA_BASE_PATH = os.getenv("USER_DATA_BASE_PATH", "./data/users")
        self.DEFAULT_USER_DATABASE_NAME = os.getenv("DEFAULT_USER_DATABASE_NAME", "user_memory")

        self.LLM_API_KEY = os.getenv("LLM_API_KEY", "")
        self.LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
        self.LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "gpt-4o-mini")

        self.UT_TEMP_SESSION_SIZE = int(os.getenv("UT_TEMP_SESSION_SIZE", "4"))
        self.UT_PERM_MEMORY_RATIO = float(os.getenv("UT_PERM_MEMORY_RATIO", "0.6"))
        self.UT_DEEP_UPDATE_INTERVAL = int(os.getenv("UT_DEEP_UPDATE_INTERVAL", "10"))
        self.UT_MAX_RECALL_ITERATIONS = int(os.getenv("UT_MAX_RECALL_ITERATIONS", "5"))
        self.UT_MAX_PERM_MEMORIES = int(os.getenv("UT_MAX_PERM_MEMORIES", "20"))

        self.ME_DATA_SOURCE_PATH = os.getenv("ME_DATA_SOURCE_PATH", "./data/locomo10_processed.json")
        self.ME_USE_LLM_RESPONSE = os.getenv("ME_USE_LLM_RESPONSE", "false").lower() == "true"
        self.ME_ACCUMULATE_MEMORIES = os.getenv("ME_ACCUMULATE_MEMORIES", "false").lower() == "true"
        self.ME_MAX_CONVERSATIONS = int(os.getenv("ME_MAX_CONVERSATIONS", "1"))

        self.RT_TEMP_SESSION_SIZE = int(os.getenv("RT_TEMP_SESSION_SIZE", "1"))


    @property
    def tr_temp_session_size(self) -> int:
        return self.RT_TEMP_SESSION_SIZE

    @property
    def me_max_conversations(self) -> int:
        return self.ME_MAX_CONVERSATIONS

    @property
    def db_stopwords_path(self) -> str:
        return self.DB_STOPWORDS_PATH

    @property
    def db_bge_model_path(self) -> str:
        return self.DB_BGE_MODEL_PATH

    @property
    def db_retrieval_top_k(self) -> int:
        return self.DB_RETRIEVAL_TOP_K

    @property
    def db_retrieval_weights(self) -> tuple:
        return self.DB_RETRIEVAL_WEIGHTS

    @property
    def db_cluster_threshold(self) -> float:
        return self.DB_CLUSTER_THRESHOLD

    @property
    def db_data_base_path(self) -> str:
        return self.DB_DATA_BASE_PATH

    @property
    def db_max_keywords(self) -> int:
        return self.DB_MAX_KEYWORDS

    @property
    def db_vector_dimension(self) -> int:
        return self.DB_VECTOR_DIMENSION

    @property
    def user_data_base_path(self) -> str:
        return self.USER_DATA_BASE_PATH

    @property
    def default_user_database_name(self) -> str:
        return self.DEFAULT_USER_DATABASE_NAME

    @property
    def llm_api_key(self) -> str:
        return self.LLM_API_KEY

    @property
    def llm_base_url(self) -> str:
        return self.LLM_BASE_URL

    @property
    def llm_model_name(self) -> str:
        return self.LLM_MODEL_NAME

    @property
    def ut_temp_session_size(self) -> int:
        return self.UT_TEMP_SESSION_SIZE

    @property
    def ut_perm_memory_ratio(self) -> float:
        return self.UT_PERM_MEMORY_RATIO

    @property
    def ut_deep_update_interval(self) -> int:
        return self.UT_DEEP_UPDATE_INTERVAL

    @property
    def ut_max_recall_iterations(self) -> int:
        return self.UT_MAX_RECALL_ITERATIONS

    @property
    def ut_max_perm_memories(self) -> int:
        return self.UT_MAX_PERM_MEMORIES

    @property
    def me_data_source_path(self) -> str:
        return self.ME_DATA_SOURCE_PATH

    @property
    def me_use_llm_response(self) -> bool:
        return self.ME_USE_LLM_RESPONSE

    @property
    def me_accumulate_memories(self) -> bool:
        return self.ME_ACCUMULATE_MEMORIES

def get_config() -> Config:
    return Config()
