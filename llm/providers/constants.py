"""
Holds the model constants used in llm.

To add a model, add the model to:
* the list of available models
* the list of tool-calling models
* the list of model costs
"""

from dataclasses import dataclass


"""Available models"""

OPENAI_MODELS = [
    # GPT 5.6
    "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
    
    # GPT 5.5
    "gpt-5.5",
    
    # GPT 5.4
    "gpt-5.4", "gpt-5.4-pro", "gpt-5.4-mini", "gpt-5.4-nano",

    # GPT 5.2 and older
    "gpt-5.2", "gpt-5.2-pro",
    "gpt-5.1",
    "gpt-5", "gpt-5-mini", "gpt-5-nano",

    # Reasoning models
    "o1", "o1-mini", "o1-pro",
    "o3", "o3-mini", "o3-pro",

    # Transitional (still in API)
    "gpt-4.1",
    
    # GPT-4 variants
    "gpt-4o", "gpt-4o-mini"
]

ANTHROPIC_MODELS = [
    # Claude 4.7 / 4.6 (latest)
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",

    # Claude 4.5
    "claude-opus-4-5-20251101",
    "claude-sonnet-4-5-20250929",
    "claude-haiku-4-5-20251001",
    
    # Claude models with strictly manual thinking
    "claude-opus-4-5-20251101-thinking",
    "claude-sonnet-4-5-20250929-thinking",
    "claude-haiku-4-5-20251001-thinking",

    # Claude 4.1
    "claude-opus-4-1-20250805",
]

ANTHROPIC_TO_BEDROCK_MODELS = {
    # Claude 4.6 (new Bedrock naming style — no full date in some cases)
    "claude-opus-4-6": "anthropic.claude-opus-4-6-v1",
    "claude-sonnet-4-6": "anthropic.claude-sonnet-4-6",
    
    # Claude 4.5
    "claude-sonnet-4-5-20250929": "anthropic.claude-sonnet-4-5-20250929-v1:0",
    "claude-haiku-4-5-20251001": "anthropic.claude-haiku-4-5-20251001-v1:0",
    
    # Claude 4.1
    "claude-opus-4-1-20250805": "anthropic.claude-opus-4-1-20250805-v1:0",
}

GEMINI_MODELS = [
    # Gemini 3.x (latest frontier)
    "gemini-3.1-pro-preview",
    "gemini-3.1-pro-preview-custom-tools",
    "gemini-3-flash-preview",
    "gemini-3.1-flash-lite",

    # Gemini 2.5 (current stable tier)
    "gemini-2.5-pro",
    "gemini-2.5-pro-preview-06-05",
    "gemini-2.5-pro-preview-05-06",

    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash-lite-preview-06-17",

    # Optional specialized variants
    "gemini-2.5-flash-image",

    # Gemini 2.0 (legacy / transitional)
    "gemini-2.0-flash-001",
    "gemini-2.0-flash",
]


# Fireworks models
FIREWORKS_MODELS = {
    # Kimi / Moonshot
    "kimi-k2.6": "accounts/fireworks/models/kimi-k2p6",

    # DeepSeek
    "deepseek-v4-pro": "accounts/fireworks/models/deepseek-v4-pro",
    
    # Qwen / Alibaba
    "qwen3.7-plus": "accounts/fireworks/models/qwen3p7-plus",
    # "qwen3.6-plus": "accounts/fireworks/models/qwen3p6-plus", # needs server

    # GLM / Z.ai
    "glm-5.1": "accounts/fireworks/models/glm-5p1",

    # MiniMax
    "minimax-m2.7": "accounts/fireworks/models/minimax-m2p7",

    # OpenAI OSS on Fireworks
    # "gpt-oss-120b": "accounts/fireworks/models/gpt-oss-120b", # needs server

    # Llama
    # "llama3.3-70b-it": "accounts/fireworks/models/llama-v3p3-70b-instruct", # needs server
}

# Fireworks deployment models
FIREWORKS_DEPLOYMENT_API_MODEL_NAME = "accounts/{account}/deployments/{deployment_id}"
FIREWORKS_MODELS_DEPLOYMENT = {
    # Kimi / Moonshot
    "kimi-k2.5": FIREWORKS_DEPLOYMENT_API_MODEL_NAME, # kimi-k2p5

    # DeepSeek
    "deepseek-v3.2": FIREWORKS_DEPLOYMENT_API_MODEL_NAME, # deepseek-v3p2
    "deepseek-r1": FIREWORKS_DEPLOYMENT_API_MODEL_NAME, # deepseek-r1
    
    # Qwen / Alibaba
    "qwen3.6-plus": FIREWORKS_DEPLOYMENT_API_MODEL_NAME, # qwen3p6-plus

    # GLM / Z.ai
    "glm-5": FIREWORKS_DEPLOYMENT_API_MODEL_NAME, # glm-5
    "glm-4.7": FIREWORKS_DEPLOYMENT_API_MODEL_NAME, # glm-4p7

    # MiniMax
    "minimax-m2.5": FIREWORKS_DEPLOYMENT_API_MODEL_NAME, # minimax-m2p5

    # OpenAI OSS on Fireworks
    "gpt-oss-120b": FIREWORKS_DEPLOYMENT_API_MODEL_NAME, # gpt-oss-120b
    "gpt-oss-20b": FIREWORKS_DEPLOYMENT_API_MODEL_NAME, # gpt-oss-20b

    # Llama
    "llama3.3-70b-it": FIREWORKS_DEPLOYMENT_API_MODEL_NAME, # llama-v3p3-70b-instruct
}

@dataclass(frozen=True)
class OSSModelRegistration:
    api_model_name: str
    vllm_max_model_len: int | None = None

# Locally served models
OSS_MODELS = {
    "llama3.3-70b-instruct": OSSModelRegistration("meta-llama/Llama-3.3-70B-Instruct"),
    "llama3.1-70b-instruct": OSSModelRegistration("meta-llama/Llama-3.1-70B-Instruct"),
    "qwen2.5-72b-instruct": OSSModelRegistration("Qwen/Qwen2.5-72B-Instruct"),
    "qwen2.5-3b-instruct": OSSModelRegistration("Qwen/Qwen2.5-3B-Instruct"),
    "qwen2.5-7b-instruct": OSSModelRegistration("Qwen/Qwen2.5-7B-Instruct"),
    "qwen2.5-14b-instruct": OSSModelRegistration("Qwen/Qwen2.5-14B-Instruct"),
    "qwen2.5-32b-instruct": OSSModelRegistration("Qwen/Qwen2.5-32B-Instruct"),
    "llama3.1-8b-instruct": OSSModelRegistration("meta-llama/Llama-3.1-8B-Instruct"),
    "llama3.2-3b-instruct": OSSModelRegistration("meta-llama/Llama-3.2-3B-Instruct"),
    "gemma-2-9b-it": OSSModelRegistration("google/gemma-2-9b-it", vllm_max_model_len=8192),
    "mistral-7b-instruct-v0.3": OSSModelRegistration("mistralai/Mistral-7B-Instruct-v0.3", vllm_max_model_len=32768),
}


"""Model Class That Supports Function Calling"""

# Fireworks models: https://docs.fireworks.ai/guides/function-calling
FUNCTION_CALLING_MODELS = {
    
    "openai": [
        # GPT-5 (all support tools)
        "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
        "gpt-5.5",
        "gpt-5.4", "gpt-5.4-pro", "gpt-5.4-mini", "gpt-5.4-nano",
        "gpt-5.2", "gpt-5.2-pro",
        "gpt-5.1",
        "gpt-5", "gpt-5-mini", "gpt-5-nano",

        # Reasoning models (support tool calling but behave differently)
        "o1", "o1-mini", "o1-pro",
        "o3", "o3-mini", "o3-pro",

        # Transitional
        "gpt-4.1",

        # Legacy but still usable
        "gpt-4o", "gpt-4o-mini",
    ],

    "anthropic": [
        # Claude 4.x (all support tool use)
        "claude-opus-4-7",
        "claude-opus-4-6",
        "claude-sonnet-4-6",
        "claude-opus-4-5-20251101",
        "claude-sonnet-4-5-20250929",
        "claude-haiku-4-5-20251001",
        "claude-opus-4-1-20250805",
    ],
    
    
    "gemini": [
        # Gemini 3.x (best)
        "gemini-3.1-pro-preview",
        "gemini-3.1-pro-preview-custom-tools",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite",

        # Gemini 2.5 (stable)
        "gemini-2.5-pro",
        "gemini-2.5-pro-preview-06-05",
        "gemini-2.5-pro-preview-05-06",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",

        # Legacy but usable
        "gemini-2.0-flash-001",
        "gemini-2.0-flash",
    ],
    
    "fireworks": [
        # Kimi / Moonshot
        "kimi-k2.6",
        "kimi-k2.5",
        # DeepSeek
        "deepseek-v4-pro",
        # Qwen / Alibaba
        "qwen3.7-plus",
        "qwen3.6-plus",
        # GLM / Z.ai
        "glm-5.1",
        # MiniMax
        "minimax-m2.7",
        "minimax-m2.5",

        # OpenAI OSS on Fireworks
        "gpt-oss-120b"
    ],
    
    "vllm": [],
    
}


"""Model pricing"""

# model costs as of 20260420, only models that support serverless
MODEL_COST_PER_1M_TOKENS = {

    # =========================
    # CHATGPT MODELS
    # =========================

    # GPT 5.6
    "gpt-5.6-sol": {"input": 5.00, "output": 30.00},
    "gpt-5.6-terra": {"input": 2.50, "output": 15.00},
    "gpt-5.6-luna": {"input": 1.00, "output": 6.00},
    
    # GPT 5.5
    "gpt-5.5": {"input": 5.00, "output": 30.00},
    
    # GPT-5.4
    "gpt-5.4": {"input": 2.50, "output": 15.00},
    "gpt-5.4-pro": {"input": 30.00, "output": 180.00},
    "gpt-5.4-mini": {"input": 0.75, "output": 4.50},
    "gpt-5.4-nano": {"input": 0.20, "output": 1.25},

    # GPT-5.2
    "gpt-5.2": {"input": 1.75, "output": 14.00},
    "gpt-5.2-pro": {"input": 21.00, "output": 168.00},

    # GPT-5.1 / GPT-5
    "gpt-5.1": {"input": 1.25, "output": 10.00},
    "gpt-5": {"input": 1.25, "output": 10.00},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
    "gpt-5-nano": {"input": 0.05, "output": 0.40},

    # Reasoning (o-series)
    "o1": {"input": 15.00, "output": 60.00},
    "o1-mini": {"input": 1.10, "output": 4.40},
    "o1-pro": {"input": 150.00, "output": 600.00},

    "o3": {"input": 2.00, "output": 8.00},
    "o3-mini": {"input": 1.10, "output": 4.40},
    "o3-pro": {"input": 20.00, "output": 80.00},

    # GPT-4.1
    "gpt-4.1": {"input": 2.00, "output": 8.00},

    # Legacy but still in your list
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},

    # =========================
    # CLAUDE MODELS
    # =========================

    # Opus (new pricing tier)
    "claude-opus-4-7": {"input": 5.00, "output": 25.00},
    "claude-opus-4-6": {"input": 5.00, "output": 25.00},

    # Sonnet
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},

    "claude-opus-4-5-20251101": {"input": 5.00, "output": 25.00},
    "claude-sonnet-4-5-20250929": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},

    # Older tier
    "claude-opus-4-1-20250805": {"input": 15.00, "output": 75.00},

    # =========================
    # GEMINI MODELS
    # =========================

    # Gemini 3.x (frontier)
    "gemini-3.1-pro-preview": {"input": 2.00, "output": 12.00},
    "gemini-3.1-pro-preview-custom-tools": {"input": 2.00, "output": 12.00},
    "gemini-3-flash-preview": {"input": 0.50, "output": 3.00},
    "gemini-3.1-flash-lite": {"input": 0.25, "output": 1.50},

    # Gemini 2.5
    "gemini-2.5-pro": {"input": 2.00, "output": 12.00},
    "gemini-2.5-pro-preview-06-05": {"input": 2.00, "output": 12.00},
    "gemini-2.5-pro-preview-05-06": {"input": 2.00, "output": 12.00},

    "gemini-2.5-flash": {"input": 0.35, "output": 1.50},
    "gemini-2.5-flash-lite": {"input": 0.20, "output": 1.00},
    "gemini-2.5-flash-lite-preview-06-17": {"input": 0.20, "output": 1.00},

    "gemini-2.5-flash-image": {"input": 0.35, "output": 1.50},

    # Gemini 2.0
    "gemini-2.0-flash-001": {"input": 0.35, "output": 1.50},
    "gemini-2.0-flash": {"input": 0.35, "output": 1.50},
    
    # =========================
    # FIREWORKS MODELS
    # =========================

    # Kimi / Moonshot
    "kimi-k2.6": {"input": 0.95, "output": 4.00},
    "kimi-k2.5": {"input": 0.60, "output": 3.00},

    # Deepseek
    "deepseek-v4-pro": {"input": 1.74, "output": 3.48},

    # Qwen / Alibaba
    "qwen3.7-plus": {"input": 0.50, "output": 3.00},
    "qwen3.6-plus": {"input": 0.50, "output": 3.00},

    # GLM / Z.ai
    "glm-5.1": {"input": 1.40, "output": 4.40},

    # Minimax
    "minimax-m2.7": {"input": 0.30, "output": 1.20},
    "minimax-m2.5": {"input": 0.30, "output": 1.20},

    # OpenAI OSS models
    "gpt-oss-120b": {"input": 0.15, "output": 0.60},
    "gpt-oss-20b": {"input": 0.07, "output": 0.30},
    
}


"""All Models"""

ALL_MODELS: set[str] = set(dict.fromkeys([
    *OPENAI_MODELS,
    *ANTHROPIC_MODELS,
    *GEMINI_MODELS,
    *FIREWORKS_MODELS,
    *FIREWORKS_MODELS_DEPLOYMENT,
    *OSS_MODELS,
]))