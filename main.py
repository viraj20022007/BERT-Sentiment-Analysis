from data_loader import load_data
from data_loader import split_data
from data_loader import tokenize_data

from imdb_dataset import IMDbDataset

from model import build_model
from train import train_model
from evaluate import evaluate


print("Loading Dataset...")
df = load_data("Test.csv")

print("Splitting Dataset...")
train_texts, val_texts, train_labels, val_labels = split_data(df)

print("Tokenizing Dataset...")
train_encodings = tokenize_data(train_texts)
val_encodings = tokenize_data(val_texts)

print("Creating Dataset...")
train_dataset = IMDbDataset(
    train_encodings,
    train_labels
)

val_dataset = IMDbDataset(
    val_encodings,
    val_labels
)

print("Building BERT Model...")
model = build_model()

print("Starting Training...")
model = train_model(
    model,
    train_dataset,
    val_dataset
)

print("\nEvaluating Model...")
evaluate(
    model,
    val_dataset,
    val_labels
)

print("\nTraining Completed Successfully!")