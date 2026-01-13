import evaluate
from datasets import load_from_disk, DatasetDict
import numpy as np

from transformers import (
   AutoTokenizer, 
   AutoModelForSequenceClassification, 
   TrainingArguments, 
   Trainer
)

model_name = "google-bert/bert-base-uncased"

ds = load_from_disk("../_data-HF/checkpoints/ds_tokenized")

classes = [feature for feature in ds.features.keys() if feature.startswith("Blabel")]
n_classes = len(classes)
class2id = {class_:id_ for id_, class_ in enumerate(classes)}
id2class = {id_:class_ for id_, class_ in enumerate(classes)}
print(classes)
print(id2class)
print(class2id)


tokenizer = AutoTokenizer.from_pretrained(model_name)

def preprocess(row: dict, tokenizer):
    out = tokenizer(
        row["text"],
        padding="max_length",
        truncation=True,
        max_length=512
    )
    out["labels"] = [float(row[label]) for label in row.keys() if label.startswith("Blabel")]
    return out
    
tokenized_ds = ds.map(lambda x: preprocess(x, tokenizer))

tokenized_ds = tokenized_ds.shuffle(seed = 2306406)

N_train = int(0.7 * len(tokenized_ds))
N_eval = int(0.15 * len(tokenized_ds))

ds_split = DatasetDict({
   "train": tokenized_ds.select(range(0                , N_train           )),
   "test":  tokenized_ds.select(range(N_train          , N_train + N_eval  )),
   "eval":  tokenized_ds.select(range(N_train + N_eval , len(tokenized_ds) )),
})
ds_split.save_to_disk("../_data/checkpoints/ds_tokenized_split")

clf_metrics = evaluate.combine(["accuracy", "f1", "precision", "recall"])

def compute_metrics(eval_pred):
   predictions, labels = eval_pred
   predictions = 1/(1 + np.exp(-predictions)) # sigmoid
   predictions = (predictions > 0.5).astype(int).reshape(-1)
   return clf_metrics.compute(predictions=predictions, references=labels.astype(int).reshape(-1))

model = AutoModelForSequenceClassification.from_pretrained(
    model_name, 
    num_labels=n_classes,
    id2label=id2class, 
    label2id=class2id,
    problem_type = "multi_label_classification"
)

training_args = TrainingArguments(
   output_dir="../models/multilabel-HF-attempt-ONE",
   learning_rate=2e-5,
   per_device_train_batch_size=4,
   per_device_eval_batch_size=4,
   num_train_epochs=3,
   weight_decay=0.01,
   eval_strategy="epoch",
   save_strategy="epoch",
   load_best_model_at_end=False,
)

trainer = Trainer(
   model           = model,
   args            = training_args,
   train_dataset   = ds_split["train"].select(range(0,100)),
   eval_dataset    = ds_split["test"].select(range(0,20)),
   tokenizer       = tokenizer,
   compute_metrics = compute_metrics,
)

trainer.train()