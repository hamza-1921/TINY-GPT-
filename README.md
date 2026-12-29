# Tiny GPT v3 — Fine-Tuning Pipeline & Evaluation

![Tiny GPT v3 Training Overview](1798549882416.jpg)

A hands-on project fine-tuning a lightweight causal language model (`./tiny_gpt_v3`) on CUDA using PyTorch and Hugging Face `transformers`. The goal is to walk through the complete LLM training lifecycle—from corpus chunking and loss monitoring to shard saving and qualitative output inspection.

---

## Training Overview

| Parameter | Value |
| :--- | :--- |
| **Device** | `cuda` |
| **Corpus Size** | 3,000 books |
| **Training Chunks** | 11,400 |
| **Validation Chunks** | 600 |
| **Epochs** | 2 / 2 |
| **Total Steps** | 2,850 |
| **Runtime** | 26m 42s |
| **Loss Function** | Default `ForCausalLMLoss` (`loss_type=None` fallback) |
| **Output Directory** | `./tiny_gpt_v3` |

---

## Loss Convergence

Training loss decreased steadily across the 2 epochs before stabilizing around `2.09`, with final evaluation loss reaching `1.948233` over 300 validation steps:

| Step | Training Loss |
| :--- | :--- |
| 50 | 2.694467 |
| 250 | 2.376489 |
| 500 | 2.264580 |
| 1000 | 2.189535 |
| 1500 | 2.116836 |
| 2000 | 2.097596 |
| 2500 | 2.070993 |
| **2850** | **2.090684** |

* **Final Training Loss (Step 2850):** `2.090684`
* **Final Validation Loss (`eval_loss`):** `1.9482332468032837`

---

## Sample Generations

Inspecting raw outputs from `./tiny_gpt_v3` highlights strong syntactic structure and domain vocabulary acquisition alongside classic small-model failure modes (cross-language hallucinations and factual drift):

> **Prompt / Output 1:**  
> *"Python is a programming language used for creating web applications. It provides powerful tools, such as JSON files and XML documents that can be retrieved using the command line... The C-library includes various libraries including Ruby's built-in functions like `get_text()` and `set_readonly()`."*

> **Prompt / Output 2:**  
> *"A neural network learns by comparing the values of different neurons to find patterns in their behavior. This can help identify hidden areas that may be causing or disrupting specific behavior..."*

> **Prompt / Output 3:**  
> *"In machine learning, backpropagation means that the algorithm learns to perform more computations and performs less computation. In this case, it is important not only for large datasets..."*

---

## Key Takeaways & Next Steps

* **Data Curation:** Noticeable blending between programming languages (Python/C/Ruby) suggests the dataset needs stricter filtering and clearer separation of technical vs. general prose.
* **Config Hygiene:** Explicitly set the loss type in the model config to avoid the `transformers` fallback warning for `ForCausalLMLoss`.
* **Roadmap for v4:** Expand evaluation metrics beyond `eval_loss`, clean training chunks, and experiment with decoding parameters (temperature, top-p, repetition penalty) to reduce garbled phrasing.

---

## Repository Assets

* `1798549882416.jpg` — Training summary infographic displaying metrics, loss curve highlights, and sample outputs.
* `./tiny_gpt_v3` — Saved model shards and tokenizer checkpoint.
