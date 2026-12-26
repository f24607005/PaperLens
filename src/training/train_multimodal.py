
import os
import csv
import torch
import torch.nn as nn


def create_collate_fn(tokenizer, max_answer_length=64):

    def collate_batch(batch):
        images = torch.stack([item["image"] for item in batch])

        questions = [
            item["question"] + " " + item["caption"]
            for item in batch
        ]

        answers = [item["answer"] for item in batch]

        tokens = tokenizer(
            answers,
            padding=True,
            truncation=True,
            max_length=max_answer_length,
            return_tensors="pt"
        )

        answer_ids = tokens["input_ids"]

        decoder_input_ids = answer_ids[:, :-1]
        labels = answer_ids[:, 1:].clone()

        labels[labels == tokenizer.pad_token_id] = -100

        return {
            "images": images,
            "questions": questions,
            "decoder_input_ids": decoder_input_ids,
            "labels": labels
        }

    return collate_batch


def train_one_epoch(model, loader, optimizer, criterion, device):

    model.train()
    model.image_encoder.eval()
    model.text_encoder.eval()

    total_loss = 0

    for batch in loader:

        images = batch["images"].to(device)
        decoder_ids = batch["decoder_input_ids"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):
            logits = model(images, batch["questions"], decoder_ids)

            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1)
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


def validate(model, loader, criterion, device):

    model.eval()
    total_loss = 0

    with torch.no_grad():

        for batch in loader:

            images = batch["images"].to(device)
            decoder_ids = batch["decoder_input_ids"].to(device)
            labels = batch["labels"].to(device)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                logits = model(images, batch["questions"], decoder_ids)

                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1)
                )

            total_loss += loss.item()

    return total_loss / max(len(loader), 1)


def save_checkpoint(path, model, optimizer, epoch, best_val_loss, history):

    os.makedirs(os.path.dirname(path), exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "fusion_state_dict": model.fusion.state_dict(),
        "prediction_head_state_dict": model.prediction_head.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "history": history
    }

    temporary_path = path + ".tmp"

    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def run_training(
    model,
    train_loader,
    val_loader,
    device,
    epochs=8,
    learning_rate=2e-4,
    latest_checkpoint_path=None,
    best_checkpoint_path=None,
    history_path=None,
    resume=True
):

    model.to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=-100)

    trainable_parameters = [
        p for p in model.parameters() if p.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=learning_rate
    )

    history = []
    start_epoch = 0
    best_val_loss = float("inf")

    # Resume from the latest completed epoch
    if resume and latest_checkpoint_path and os.path.exists(latest_checkpoint_path):

        checkpoint = torch.load(
            latest_checkpoint_path,
            map_location=device,
            weights_only=False
        )

        model.fusion.load_state_dict(checkpoint["fusion_state_dict"])
        model.prediction_head.load_state_dict(
            checkpoint["prediction_head_state_dict"]
        )

        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"]
        best_val_loss = checkpoint["best_val_loss"]
        history = checkpoint["history"]

        print(f"Resuming from completed epoch {start_epoch}")

    else:
        print("Starting new training run.")

    for epoch in range(start_epoch, epochs):

        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )

        val_loss = validate(
            model, val_loader, criterion, device
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}",
            flush=True
        )

        # Save the best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            if best_checkpoint_path:
                save_checkpoint(
                    best_checkpoint_path,
                    model,
                    optimizer,
                    epoch + 1,
                    best_val_loss,
                    history
                )

        # Save latest progress after every epoch
        if latest_checkpoint_path:
            save_checkpoint(
                latest_checkpoint_path,
                model,
                optimizer,
                epoch + 1,
                best_val_loss,
                history
            )

        # Save training history
        if history_path:
            os.makedirs(os.path.dirname(history_path), exist_ok=True)

            with open(history_path, "w", newline="") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["epoch", "train_loss", "val_loss"]
                )
                writer.writeheader()
                writer.writerows(history)

        print("Checkpoint and training history saved.", flush=True)

    print("\nTraining run finished.")

    return history
