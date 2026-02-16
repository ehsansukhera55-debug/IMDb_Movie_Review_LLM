# IMDb Movie Review Analyzer (LLM Fine-Tuning) 

## Overview
This project demonstrates **Transfer Learning** and **Large Language Model (LLM)** fine-tuning. Using the Hugging Face ecosystem, I took a pre-trained **DistilBERT** model (which already understands the English language) and fine-tuned it to classify IMDb movie reviews as either Positive or Negative.



## Key Features
* **Transformer Architecture:** Leveraged DistilBERT, a lighter, faster version of Google's BERT, utilizing self-attention mechanisms to understand deep context.
* **Custom Tokenization:** Implemented a strict 512-token limit using truncation and padding, alongside a `DataCollatorWithPadding` to dynamically handle variable-length sequences and optimize memory.
* **Fine-Tuning Pipeline:** Utilized the Hugging Face `Trainer` API and PyTorch to adapt the pre-trained model to a specific binary classification task.
* **GPU Acceleration:** Configured the training loop to leverage `accelerate` and CUDA for high-performance tensor computations.

## Tech Stack
* **Hugging Face:** `transformers`, `datasets`
* **Deep Learning:** **PyTorch**
* **Python**

## How to Run
Since the saved model weights are too large for GitHub, you can reproduce the fine-tuning process by running the notebook:

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
