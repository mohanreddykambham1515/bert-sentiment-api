import numpy as np
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

from datasets import load_dataset
from sklearn.metrics import accuracy_score


dataset = load_dataset('imdb')

train_dataset = dataset['train'].shuffle(seed=42).select(range(2000))
test_dataset = dataset['test'].shuffle(seed=42).select(range(500))


model_name = 'bert-base-uncased'

tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenizer_function(example):
    return tokenizer(
        example['text'],
        max_length = 128,
        padding = 'max_length',
        truncation = True 
    )

tokenized_train = train_dataset.map(
    tokenizer_function,
    batched = True
)

tokenized_test = test_dataset.map(
    tokenizer_function,
    batched=True
)

tokenized_train = tokenized_train.remove_columns(['text'])
tokenized_test = tokenized_test.remove_columns(['text'])

tokenized_train.set_format('torch')
tokenized_test.set_format('torch')


model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels= 2
)

def compute_metrics(eval_pred):
    logits,labels = eval_pred
    prediction= np.argmax(logits,axis=1)
    accuracy = accuracy_score(labels,prediction)

    return {'accuracy': accuracy}


training_args = TrainingArguments(
    output_dir = './bert_output',
    num_train_epochs=1,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    evaluation_strategy='epoch',
    save_strategy = 'epoch',
    logging_steps=100,
    learning_rate=2e-5
)

trainer = Trainer(
    model = model,
    train_dataset = tokenized_train,
    eval_dataset = tokenized_test,
    compute_metrics=compute_metrics,
    args = training_args,
    tokenizer= tokenizer
)

trainer.train()

save_path= './saved_model'

model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print('model saved successfully')