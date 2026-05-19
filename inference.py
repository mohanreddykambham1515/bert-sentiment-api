import torch

from transformers import(
    AutoTokenizer,
    AutoModelForSequenceClassification
)

model_path = './saved_model'

tokenizer = AutoTokenizer.from_pretrained(model_path)

model= AutoModelForSequenceClassification.from_pretrained(model_path)


model.eval()


text = 'i am not like this movie'


inputs = tokenizer(
    text,
    return_tensors = 'pt',
    truncation = True,
    padding = True,
    max_length = 128
)

with torch.no_grad():
    outputs = model(**inputs)

logits = outputs.logits
prediction = torch.argmax(
    logits,
    dim=-1
).item()


if prediction == 1:
    print('positive review')
else:
    print('negative review')
