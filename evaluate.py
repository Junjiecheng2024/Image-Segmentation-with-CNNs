import os
import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader

from args import get_args
from model import UNetLext
from dataset import KneeSegDataset


@torch.no_grad()
def run_inference(model, data_loader, device, df_paths, out_mask_dir, out_overlay_dir,
                  threshold: float = 0.5):
    """Run inference on test set and save prediction masks and overlays."""
    os.makedirs(out_mask_dir, exist_ok=True)
    os.makedirs(out_overlay_dir, exist_ok=True)

    model.eval()
    idx_global = 0

    for batch in data_loader:
        images = batch["image"].to(device)
        logits = model(images)
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()

        bs = images.size(0)
        preds_np = preds[:, 0].cpu().numpy()

        for i in range(bs):
            orig_path = str(df_paths[idx_global])
            idx_global += 1

            base = os.path.splitext(os.path.basename(orig_path))[0]
            mask_out_path = os.path.join(out_mask_dir, f"{base}_pred_mask.png")
            overlay_out_path = os.path.join(out_overlay_dir, f"{base}_overlay.png")

            mask = (preds_np[i] * 255).astype(np.uint8)
            cv2.imwrite(mask_out_path, mask)

            img = cv2.imread(orig_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            color_mask = np.zeros_like(img_color)
            color_mask[:, :, 2] = mask
            overlay = cv2.addWeighted(img_color, 0.7, color_mask, 0.3, 0)
            cv2.imwrite(overlay_out_path, overlay)


def main():
    args = get_args()

    test_csv = os.path.join(args.csv_dir, "test.csv")
    if not os.path.isfile(test_csv):
        raise FileNotFoundError(f"Test CSV not found: {test_csv}")

    df_test = pd.read_csv(test_csv)
    if "xrays" not in df_test.columns:
        raise ValueError("test.csv must contain column 'xrays'.")

    test_dataset = KneeSegDataset(
        df=df_test,
        img_col="xrays",
        mask_col=None,
        has_mask=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device for evaluation: {device}")

    model = UNetLext(
        input_channels=1,
        output_channels=1,
        pretrained=False,
        restore_weights=False,
    ).to(device)

    ckpt_path = os.path.join(args.out_dir, "best_model.pth")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"Cannot find best_model.pth at {ckpt_path}. Please complete training first."
        )

    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    print(f"Loaded weights from {ckpt_path}")

    out_mask_dir = os.path.join(args.out_dir, "pred_masks")
    out_overlay_dir = os.path.join(args.out_dir, "overlays")

    run_inference(
        model=model,
        data_loader=test_loader,
        device=device,
        df_paths=df_test["xrays"].tolist(),
        out_mask_dir=out_mask_dir,
        out_overlay_dir=out_overlay_dir,
        threshold=0.5,
    )

    print("Evaluation finished.")
    print(f"Predicted masks saved to: {out_mask_dir}")
    print(f"Overlay images saved to: {out_overlay_dir}")


if __name__ == "__main__":
    main()
