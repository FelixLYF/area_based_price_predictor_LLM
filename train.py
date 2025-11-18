import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments
from torch.utils.data import Dataset

#Load dataset (below used is just a concat of some of the sets)
df = pd.read_csv("2022-2024_crime.csv")

#Prep input and target text
df["input_text"] = (
    "Predict price for a property with: "
    + "Area: " + df["Area"].astype(str)
    + ", Beds: " + df["Beds"].astype(str)
    + ", Baths: " + df["Baths"].astype(str)
    + ", Parking: " + df["Parking"].astype(str)
    + ", Type: " + df["Property Type"]
    + ", Suburb: " + df["Suburb"]
    + ", LGA: " + df["LGA"]
    + ", Month: " + df["Month"].astype(str)
    + ", Year: " + df["Year"].astype(str)
    + ", Crime Rate: " + df["Crime Rate Percentage"].astype(str)
)

df["target_text"] = df["Price/Rent"].astype(str)

#Train-test split 80/20
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["input_text"].tolist(),
    df["target_text"].tolist(),
    test_size=0.2,
    random_state=42
)

#Load tokenizer and model
model_name = "t5-base"
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

#Tokenize
train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=512)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=512)
train_labels_enc = tokenizer(train_labels, truncation=True, padding=True, max_length=32)
val_labels_enc = tokenizer(val_labels, truncation=True, padding=True, max_length=32)

#Dataset class
class RealEstateDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels["input_ids"])

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.encodings["input_ids"][idx]),
            "attention_mask": torch.tensor(self.encodings["attention_mask"][idx]),
            "labels": torch.tensor(self.labels["input_ids"][idx])
        }

#Wrap in PyTorch Dataset
train_dataset = RealEstateDataset(train_encodings, train_labels_enc)
val_dataset = RealEstateDataset(val_encodings, val_labels_enc)

training_args = TrainingArguments(
    output_dir="./results_",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    logging_dir="./logs_",
    logging_steps=10,
)


#Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
)

#Train
trainer.train()

#Save model
model.save_pretrained("./t5_base-price-predictor")
tokenizer.save_pretrained("./t5_base-price-predictor")
