"""Base model and LoRA preparation helpers."""

import torch.nn as nn


def load_tokenizer(model_name):
    """Load a tokenizer from Hugging Face."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    missing_pad = getattr(tokenizer, "pad_token", None) is None
    if missing_pad and hasattr(tokenizer, "eos_token"):
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(model_name):
    """Load the base causal language model."""
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name)


def create_lora_config():
    """Create the PEFT LoRA configuration."""
    from peft import LoraConfig, TaskType

    return LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["c_attn"],
    )


def prepare_model_for_training(model):
    """Prepare a base model for parameter-efficient training."""
    if isinstance(model, nn.Module):
        from peft import get_peft_model

        if getattr(model, "config", None) is not None:
            model.config.use_cache = False
        model = get_peft_model(model, create_lora_config())
    model.is_prepared = True
    return model
