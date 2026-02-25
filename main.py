from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# 1. Initialize the FastAPI App
app = FastAPI(
    title="IMDb Sentiment Analysis API",
    description="An AI API that predicts if a movie review is Positive or Negative.",
    version="1.0"
)

# 2. Define the Input Data Format
# This tells FastAPI to expect a JSON package containing a "text" string
class ReviewRequest(BaseModel):
    text: str

# 3. Load the Model and Tokenizer globally (so it only loads once on startup)
print("Loading AI Model into memory. Please wait...")
MODEL_PATH = "."  # The folder where we saved DistilBERT
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

tokenizer = DistilBertTokenizer.from_pretrained(MODEL_PATH)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_PATH).to(device)
model.eval()  # Set model to evaluation mode (turns off training layers)
print("Model loaded successfully!")

# 4. Create the Prediction Endpoint
@app.post("/predict")
def predict_sentiment(request: ReviewRequest):
    # Convert incoming text into tokens
    inputs = tokenizer(
        request.text, 
        return_tensors="pt", 
        truncation=True, 
        padding=True, 
        max_length=512
    ).to(device)
    
    # Make prediction without tracking gradients (saves memory)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predicted_class_id = logits.argmax().item()
        
        # Calculate confidence percentage
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        confidence = probabilities[0][predicted_class_id].item()
    
    # Map ID to human-readable label
    labels = ['Negative 😡', 'Positive 🤩']
    
    # Return the final JSON response
    return {
        "sentiment": labels[predicted_class_id],
        "confidence_score": f"{confidence * 100:.2f}%",
        "original_review": request.text
    }