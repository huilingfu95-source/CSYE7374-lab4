"""Dataset loading, preparation, and tokenization helpers."""

import json

from .config import MAX_LENGTH


def load_dataset(path):
    """Load a JSON list of labeled issue examples."""
    with open(path, encoding="utf-8") as dataset_file:
        examples = json.load(dataset_file)
    if not isinstance(examples, list):
        raise ValueError("dataset must be a JSON list")
    return [prepare_example(example) for example in examples]


def prepare_example(example):
    """Validate and normalize one issue example."""
    if not isinstance(example, dict):
        raise ValueError("example must be an object")
    text = example.get("text")
    label = example.get("label")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("label must be a non-empty string")
    return {"text": text.strip(), "label": label.strip()}


def format_example(example):
    """Turn one labeled issue into the training prompt."""
    prepared = prepare_example(example)
    return f"Issue: {prepared['text']}\nLabel: {prepared['label']}"


def tokenize_dataset(dataset, tokenizer):
    """Tokenize prepared examples with a Hugging Face tokenizer."""
    tokenized = []
    for example in dataset:
        encoded = tokenizer(
            format_example(example),
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
        )
        input_ids = encoded["input_ids"]
        item = {"input_ids": input_ids, "labels": list(input_ids)}
        if "attention_mask" in encoded:
            item["attention_mask"] = encoded["attention_mask"]
        tokenized.append(item)
    return tokenized
