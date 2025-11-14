import os
import torch
import torch.nn as nn

from utils import dice_loss_from_logits, dice_score_from_logits


def train_model(model, train_loader, val_loader, device, args):
    """Training and validation loop with BCE + Dice loss.
    
    Monitors validation Dice score and saves best model checkpoint.
    """
    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.wd,
    )

    bce_loss_fn = nn.BCEWithLogitsLoss()

    best_val_dice = 0.0
    num_epochs = int(args.epochs)

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        n_train = 0

        for batch in train_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            optimizer.zero_grad()
            logits = model(images)

            bce = bce_loss_fn(logits, masks)
            dice = dice_loss_from_logits(logits, masks)
            loss = bce + dice

            loss.backward()
            optimizer.step()

            bs = images.size(0)
            running_loss += loss.item() * bs
            n_train += bs

        train_loss = running_loss / max(n_train, 1)

        model.eval()
        val_loss_sum = 0.0
        val_dice_sum = 0.0
        n_val = 0

        with torch.no_grad():
            for batch in val_loader:
                images = batch["image"].to(device)
                masks = batch["mask"].to(device)

                logits = model(images)

                bce = bce_loss_fn(logits, masks)
                dice = dice_loss_from_logits(logits, masks)
                loss = bce + dice

                bs = images.size(0)
                val_loss_sum += loss.item() * bs
                dice_score = dice_score_from_logits(logits, masks)
                val_dice_sum += dice_score * bs
                n_val += bs

        val_loss = val_loss_sum / max(n_val, 1)
        val_dice = val_dice_sum / max(n_val, 1)

        print(
            f"Epoch [{epoch}/{num_epochs}] "
            f"- Train Loss: {train_loss:.4f} "
            f"- Val Loss: {val_loss:.4f} "
            f"- Val Dice: {val_dice:.4f}"
        )

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            os.makedirs(args.out_dir, exist_ok=True)
            ckpt_path = os.path.join(args.out_dir, "best_model.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  New best model saved to {ckpt_path} (Val Dice={best_val_dice:.4f})")
