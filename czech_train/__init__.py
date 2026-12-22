"""Student model training (#60, #63): full-parameter SFT of small causal LMs on training exports (#24).

Heavy dependencies (torch, transformers, accelerate, clearml) come from the optional ``train`` extra:
``uv sync --extra train``. ``config`` and the tokenisation part of ``data`` need only transformers'
tokenizer, so they import torch lazily.
"""
