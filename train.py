import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW


def train_model(
    model,
    train_dataset,
    val_dataset,
    epochs=3,
    batch_size=16,
    lr=2e-5
):

    print("Creating DataLoader...")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    print(f"Training Samples : {len(train_dataset)}")
    print(f"Total Batches    : {len(train_loader)}")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Using Device     : {device}")

    model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=lr
    )

    for epoch in range(epochs):

        print(f"\n{'='*15} Epoch {epoch+1}/{epochs} {'='*15}")

        model.train()

        total_loss = 0

        for i, batch in enumerate(train_loader):

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            # Show progress every 10 batches
            if (i + 1) % 10 == 0 or (i + 1) == len(train_loader):
                print(
                    f"Batch {i+1}/{len(train_loader)} "
                    f"| Loss: {loss.item():.4f}"
                )

        avg_loss = total_loss / len(train_loader)

        print(f"\nEpoch {epoch+1} Completed")
        print(f"Average Training Loss : {avg_loss:.4f}")

    print("\nSaving trained model...")

    model.save_pretrained("sentiment_model")

    print("Model saved successfully in 'sentiment_model/' folder.")

    return model