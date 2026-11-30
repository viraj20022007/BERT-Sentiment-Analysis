import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report


def evaluate(model, val_dataset, val_labels):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.eval()

    loader = DataLoader(
        val_dataset,
        batch_size=16
    )

    predictions = []

    with torch.no_grad():

        for batch in loader:

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            preds = torch.argmax(outputs.logits, dim=1)

            predictions.extend(preds.cpu().numpy())

    print("\nClassification Report\n")

    print(classification_report(val_labels, predictions))