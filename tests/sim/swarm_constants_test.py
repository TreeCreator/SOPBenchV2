from llm.providers.constants import (
    OPENAI_MODELS,
    ANTHROPIC_MODELS,
    GEMINI_MODELS,
    FIREWORKS_MODELS,
    FIREWORKS_MODELS_DEPLOYMENT,
    FUNCTION_CALLING_MODELS,
    MODEL_COST_PER_1M_TOKENS,
)

import re

def test_swarm_constants_consistency():
    # check every model listed in the possible models have their costs written
    all_models = [*OPENAI_MODELS, *ANTHROPIC_MODELS, *GEMINI_MODELS, *FIREWORKS_MODELS]
    for m in all_models:
        assert m in MODEL_COST_PER_1M_TOKENS or re.sub("-thinking", "", m) in MODEL_COST_PER_1M_TOKENS
    # check that the function calling models is a subset of all models
    key_mapping = {
        "openai": OPENAI_MODELS,
        "anthropic": ANTHROPIC_MODELS,
        "gemini": GEMINI_MODELS,
        "fireworks": {*FIREWORKS_MODELS, *FIREWORKS_MODELS_DEPLOYMENT},
    }
    for m in key_mapping:
        assert set(FUNCTION_CALLING_MODELS[m]) <= set(key_mapping[m])
