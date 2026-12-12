"""Evaluation helpers for base and fine-tuned models."""

from . import config
from .data import load_dataset
from .model import load_base_model, load_tokenizer


def load_finetuned_model(model_name, adapter_path):
    """Load a base model with a saved PEFT adapter."""
    from peft import PeftModel

    tokenizer = load_tokenizer(model_name)
    model = PeftModel.from_pretrained(load_base_model(model_name), adapter_path)
    model.eval()
    return model, tokenizer


def _normalize_prediction(decoded):
    text = decoded
    if "Label:" in text:
        text = text.split("Label:")[-1]
    token = text.strip().split()[0] if text.strip() else ""
    return token.strip(".,:;").lower()


def predict(model, tokenizer, text):
    """Generate a label prediction for one issue."""
    prompt = f"Issue: {text}\nLabel:"
    inputs = tokenizer(prompt, return_tensors="pt")
    output_ids = model.generate(
        **inputs,
        max_new_tokens=5,
        do_sample=False,
        pad_token_id=getattr(tokenizer, "eos_token_id", None),
    )
    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return _normalize_prediction(decoded)


def evaluate_model(model, tokenizer, test_data):
    """Calculate total examples, correct predictions, and accuracy."""
    correct_predictions = 0
    for example in test_data:
        try:
            prediction = predict(model, tokenizer, example["text"])
        except Exception:
            prediction = ""
        expected = str(example["label"]).strip().lower()
        if prediction == expected:
            correct_predictions += 1
    total_examples = len(test_data)
    accuracy = correct_predictions / total_examples if total_examples else 0.0
    return {
        "total_examples": total_examples,
        "correct_predictions": correct_predictions,
        "accuracy": accuracy,
    }


def _print_details(name, model, tokenizer, test_data):
    print(name)
    for example in test_data:
        try:
            prediction = predict(model, tokenizer, example["text"])
        except Exception as exc:
            prediction = f"error: {exc}"
        print(f"  expected={example['label']} predicted={prediction}")
    print(evaluate_model(model, tokenizer, test_data))


if __name__ == "__main__":
    test_data = load_dataset(config.TEST_PATH)
    tokenizer = load_tokenizer(config.MODEL_NAME)
    base_model = load_base_model(config.MODEL_NAME)
    base_model.eval()
    _print_details("base", base_model, tokenizer, test_data)
    tuned_model, tuned_tokenizer = load_finetuned_model(
        config.MODEL_NAME, config.OUTPUT_DIR
    )
    _print_details("finetuned", tuned_model, tuned_tokenizer, test_data)
