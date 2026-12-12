"""Training pipeline for the LoRA adapter."""

from .config import get_training_config
from .data import load_dataset, tokenize_dataset
from .model import load_base_model, load_tokenizer, prepare_model_for_training


def _training_arguments_factory():
    import transformers

    defined_on_type = type(transformers).__dict__.get("TrainingArguments")
    if defined_on_type is not None:
        return defined_on_type
    return transformers.TrainingArguments


def create_trainer(model, tokenizer, train_dataset, training_config):
    """Create a Hugging Face Trainer for the prepared dataset."""
    from transformers import Trainer

    training_arguments = _training_arguments_factory()
    args = training_arguments(
        output_dir=training_config["output_dir"],
        num_train_epochs=training_config["num_epochs"],
        learning_rate=training_config["learning_rate"],
        per_device_train_batch_size=2,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        use_cpu=True,
    )
    return Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
    )


def save_model(model, output_dir):
    """Save the trained adapter and tokenizer artifacts."""
    output_dir = str(output_dir)
    model.save_pretrained(output_dir)
    return output_dir


def train_model():
    """Load data, prepare a LoRA model, train it, and save the adapter."""
    training_config = get_training_config()
    examples = load_dataset(training_config["train_path"])
    tokenizer = load_tokenizer(training_config["model_name"])
    tokenized = tokenize_dataset(examples, tokenizer)
    model = prepare_model_for_training(load_base_model(training_config["model_name"]))
    trainer = create_trainer(model, tokenizer, tokenized, training_config)
    trainer.train()
    output_dir = save_model(model, training_config["output_dir"])
    tokenizer.save_pretrained(output_dir)
    return output_dir


if __name__ == "__main__":
    print(train_model())
