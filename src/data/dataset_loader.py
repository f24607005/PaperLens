
import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class SPIQADataset(Dataset):

    def __init__(self, csv_file, image_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = os.path.join(
            self.image_dir,
            row["paper_id"],
            row["reference"]
        )

        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return {
            "image": image,
            "question": str(row["question"]),
            "caption": str(row["caption"]),
            "answer": str(row["answer"]),
            "paper_id": row["paper_id"]
        }
