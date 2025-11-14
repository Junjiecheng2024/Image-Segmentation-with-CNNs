import os
import torch
import pandas as pd
from torch.utils.data import DataLoader

from args import get_args
from dataset import KneeSegDataset
from model import UNetLext
from trainer import train_model


def main():
    args = get_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train_csv = os.path.join(args.csv_dir, "train.csv")
    val_csv = os.path.join(args.csv_dir, "val.csv")

    if not os.path.isfile(train_csv):
        raise FileNotFoundError(f"Train CSV not found: {train_csv}")
    if not os.path.isfile(val_csv):
        raise FileNotFoundError(f"Val CSV not found: {val_csv}")

    df_train = pd.read_csv(train_csv)
    df_val = pd.read_csv(val_csv)

    train_dataset = KneeSegDataset(
        df=df_train,
        img_col="xrays",
        mask_col="masks",
        has_mask=True,
    )

    val_dataset = KneeSegDataset(
        df=df_val,
        img_col="xrays",
        mask_col="masks",
        has_mask=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = UNetLext(
        input_channels=1,
        output_channels=1,
        pretrained=False,
        restore_weights=False,
    )

    train_model(model, train_loader, val_loader, device, args)


if __name__ == "__main__":
    main()
