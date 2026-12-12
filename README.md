# LLMOps Assignment 2: ModelOps

Assignment 2 builds on PromptOps from Assignment 1 by adapting a lightweight Hugging Face language model with parameter-efficient LoRA fine-tuning.

## Objective

You will build the workflow:

```text
Dataset -> Prepare -> Tokenize -> Fine-Tune -> Save Model -> Evaluate -> Compare
```

The task is software issue classification using a small labeled dataset. The instructor-selected starter model is configured as `sshleifer/tiny-gpt2` in `src/config.py`. Do not replace it unless instructed.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

## Test-Driven Workflow

Start by running the tests. The starter repository intentionally contains real failing tests because many functions contain `# TODO: STUDENT IMPLEMENT` placeholders.

```bash
make test
```

Then:

1. Read each failing test.
2. Find the associated TODO in `src/`.
3. Ask GitHub Copilot to explain or implement the missing behavior.
4. Implement and review the code.
5. Run `make test` again.
6. Run linting and the complete check.

Unit tests use small fakes and mocks where possible. They should not download a model or perform a training run.

## Required Commands

```bash
make install
make test
make lint
make check
make train
make evaluate
```

Run `make check` before submitting. All tests and Ruff checks must pass.

## Assignment Tasks

Complete the TODOs in:

- `src/config.py`: return training settings.
- `src/data.py`: load, validate, and tokenize examples.
- `src/model.py`: load the model and tokenizer, configure PEFT/LoRA, and prepare the model.
- `src/train.py`: create a Trainer, run training, and save adapter artifacts.
- `src/evaluate.py`: load the adapter, predict labels, and calculate evaluation results.
- `tests/`: complete or improve the tests marked with TODOs as part of your engineering work.

Use LoRA/PEFT rather than full-model fine-tuning. Keep the dataset and training settings small enough for modest hardware.

## Evaluation Report

After training and evaluation, record your results here:

```text
Base Model
Accuracy: 0%

Fine-Tuned Model
Accuracy: 0%
```

1. Did fine-tuning improve the results?

   No. Both models got 0 of 6 test issues correct. After one epoch the adapter still generated the same unrelated words, "stairs" or "factors", instead of a class label.

2. Which examples were difficult?

   All six were missed: performance, authentication, database, networking, deployment, and configuration. The model never produced any of those label words.

3. What effect did the training data have?

   The training file has one example for each class, six rows in total. Loss stayed near 10.8 for the whole epoch, so the data was too small for the adapter to connect an issue description with its label.

4. What would you change in the dataset?

   Add many more examples per class, vary the wording, and keep the classes balanced. Hold some rows out for validation so a change in accuracy is not just noise from six test items.

5. What are the limitations of this experiment?

   `tiny-gpt2` has very little capacity, and predicting a label by generating text is a weak classifier. One epoch on six examples cannot teach six categories. A 0% or 100% score on six rows would also be a noisy estimate, and this setup does not show how the model would behave on real incidents.

The goal is to understand the ModelOps workflow, not to achieve a particular accuracy target.

## Copilot Policy

GitHub Copilot may help explain Hugging Face, datasets, PEFT/LoRA, Trainer, test failures, and Ruff errors. You remain responsible for reviewing, understanding, and validating the generated code.
