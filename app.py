import torch

from fastapi import FastAPI

from pydantic import BaseModel

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

app = FastAPI()

model_path= "distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(model_path)
model= AutoModelForSequenceClassification.from_pretrained(model_path)

model.eval()

class ReviewRequest(BaseModel):
    text:str

@app.get('/')
def home():
    return{
        'message': 'bert sentiment api running'
    }

@app.post('/predict')
def predict(review: ReviewRequest):
    inputs = tokenizer(
        review.text,
        return_tensors= 'pt',
        truncation = True,
        padding = True,
        max_length = 128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    prediction = torch.argmax(
        outputs.logits,
        dim = -1
    ).item()

    if prediction == 1:
        sentiment= 'Positive'
    else:
        sentiment= 'Negative'
    return {
        'review': review.text,
        'sentiment': sentiment
    }
