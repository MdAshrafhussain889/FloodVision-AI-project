from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image


class SegmentationDataset(Dataset):
    def __init__(self, root_dirs, transform):
        self.pairs = []
        for root in root_dirs:
            img_dir = root / "images"
            mask_dir = root / "masks"
            if not img_dir.exists():
                continue
            mask_stems = {p.stem: p for p in mask_dir.iterdir()}
            for img_path in sorted(img_dir.iterdir()):
                mask_path = mask_stems.get(img_path.stem)
                if mask_path is not None:
                    self.pairs.append((img_path, mask_path))
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        return self.transform(image, mask)
