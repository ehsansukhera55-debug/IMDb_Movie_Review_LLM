# IMDb Sentiment Analysis API

An AI-powered REST API that predicts whether a movie review is Positive or Negative using a fine-tuned DistilBERT model.

## Features
* **Sentiment Classification**: Analyzes text and returns a "Positive 🤩" or "Negative 😡" label.
* **Confidence Score**: Provides a percentage indicating the model's certainty.
* **FastAPI Backend**: Fast, modern, and interactive web framework.
* **Dockerized**: Containerized for seamless cloud deployment.

## Tech Stack
* Python
* PyTorch
* Hugging Face Transformers (DistilBERT)
* FastAPI & Uvicorn
* Docker

## Live API
This API is actively deployed on Hugging Face Spaces.
* **Interactive API Docs (Swagger UI)**: [https://ehsansukhera-imdb-sentiment-api.hf.space/docs](https://ehsansukhera-imdb-sentiment-api.hf.space/docs)

## API Endpoints

### 1. Health Check
* **URL**: `/`
* **Method**: `GET`
* **Description**: Verifies that the API is running.
* **Success Response**: 
  ```json
  {"status": "My API is alive!"}

## How to Run
Since the saved model weights are too large for GitHub, you can reproduce the fine-tuning process by running the notebook:

1. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
