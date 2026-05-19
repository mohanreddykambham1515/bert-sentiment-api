import torch

from fastapi import FastAPI

from pydantic import BaseModel

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

app = FastAPI()

model_path= './saved_model'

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

@app.post('/predicti')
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
        print('positive')
    else:
        print('negative')
