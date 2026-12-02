"""LLM configuration for Groq-hosted models."""

# Availability verified against GET /openai/v1/models on 2 Dec 2026 (HTTP 200).
MODELS = [
    {"key": "gpt_oss_20b", "id": "openai/gpt-oss-20b", "provider": "groq", "family": "OpenAI", "size": "20B", "role": "small"},
    {"key": "gpt_oss_120b", "id": "openai/gpt-oss-120b", "provider": "groq", "family": "OpenAI", "size": "120B", "role": "large"},
    {"key": "qwen3_8_27b", "id": "qwen/qwen3.8-27b", "provider": "groq", "family": "Alibaba", "size": "27B", "role": "other-family"},
    {"key": "allam_2_7b", "id": "allam-2-7b", "provider": "groq", "family": "Allam", "size": "7B", "role": "optional", "enabled": False},
]

TEMPERATURE = 0
MAX_TOKENS = 4096
REASONING_EFFORT = "low"
TIMEOUT = 30.0
RETRIES = 1
