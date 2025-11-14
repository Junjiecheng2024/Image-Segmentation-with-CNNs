import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset


class KneeSegDataset(Dataset):
    """Dataset for knee X-ray binary segmentation.
    
    Args:
        df: DataFrame containing image and mask paths
        img_col: Column name for image paths
        mask_col: Column name for mask paths (None for test set)
        root_dir: Optional prefix directory for relative paths
        has_mask: Whether masks are available
        transform: Optional transform applied to samples
    """

    def __init__(
        self,
        df,
        img_col: str = "xray_path",
        mask_col: str | None = "mask_path",
        root_dir: str = "",
        has_mask: bool = True,
        transform=None,
    ):
        self.df = df.reset_index(drop=True)
        self.img_col = img_col
        self.mask_col = mask_col
        self.root_dir = root_dir
        self.has_mask = has_mask and (mask_col is not None)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def _read_grayscale_image(self, path: str) -> np.ndarray:
        """Load grayscale image and normalize to [0,1] range with shape (1,H,W)."""
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found or cannot be read: {path}")
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        return img

    def _read_mask(self, path: str) -> np.ndarray:
        """Load binary mask with shape (1,H,W), converting non-zero pixels to foreground."""
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Mask not found or cannot be read: {path}")
        mask = (mask > 0).astype(np.float32)
        mask = np.expand_dims(mask, axis=0)
        return mask

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

        img_rel = str(row[self.img_col])
        img_path = os.path.join(self.root_dir, img_rel) if self.root_dir else img_rel
        image = self._read_grayscale_image(img_path)

        sample = {"image": torch.from_numpy(image)}

        if self.has_mask:
            mask_rel = row[self.mask_col]
            if isinstance(mask_rel, str) and mask_rel.strip():
                mask_path = os.path.join(self.root_dir, mask_rel) if self.root_dir else mask_rel
                mask = self._read_mask(mask_path)
                sample["mask"] = torch.from_numpy(mask)
            else:
                h, w = image.shape[1], image.shape[2]
                sample["mask"] = torch.zeros((1, h, w), dtype=torch.float32)

        if self.transform is not None:
            sample = self.transform(sample)

        return sample
