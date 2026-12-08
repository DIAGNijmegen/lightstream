import pyvips
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from pathlib import Path
from functools import partial

import pandas as pd

from lightstream.pl import StreamingClassifier
from lightstream.models import streaming_resnet18, streaming_resnet34, streaming_resnet50
from lightning.pytorch import Trainer

class CamelyonDataset(Dataset):
    def __init__(self, image_dir, label_csv, mode="train"):
        super().__init__()

        self.image_dir = image_dir
        self.df = pd.read_csv(label_csv)

        if mode == "train":
            self.df = self.df[~self.df["image"].str.startswith("test_")]
        else:
            self.df = self.df[self.df["image"].str.startswith("test_")]

        self.df['label'] = self.df['type'].apply(lambda x: 1 if x == "tumor" else 0)


    def __len__(self):
        return len(self.df)

    def __getitem__(self, item):
        label = self.df["label"].iloc[item]
        img_name = self.df["image"].iloc[item]
        img_path = self.image_dir / Path(img_name)

        img = pyvips.Image.new_from_file(str(img_path), page=4)
        img = torch.Tensor(img.numpy()).permute(2,0,1)  # Don't need to normalize, is done within streaming on gpu

        return img, label

def configure_model(encoder="resnet18", tile_size=2560):
    # Lightning invokes this factory in setup(), after distributed initialization.
    factories = {
        "resnet18": (streaming_resnet18, 512),
        "resnet34": (streaming_resnet34, 512),
        "resnet50": (streaming_resnet50, 2048),
    }
    factory, channels = factories[encoder]
    engine_factory = partial(factory, tile_size=tile_size, weights="DEFAULT")
    head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, 2))
    loss_fn = nn.CrossEntropyLoss()
    return StreamingClassifier(
        engine_factory=engine_factory,
        head=head,
        loss_fn=loss_fn,
        accumulate_grad_batches=1,
    )


if __name__ == "__main__":
    encoder = "resnet18"
    tile_size = 2560
    label_csv_path = Path.cwd() / Path("reference.csv")
    image_dir = "/data/temporary/archives/breast/camelyon/camelyon16_packed_0.5mpp/packed"

    model = configure_model(encoder, tile_size)

    # Since this is just an example, just validate on the test set.
    train_dataset = CamelyonDataset(image_dir, label_csv_path, mode="train")
    train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    test_dataset = CamelyonDataset(image_dir, label_csv_path, mode="test")
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=True)

    trainer = Trainer(devices=1, accelerator='gpu')
    trainer.fit(model, train_dataloader, test_dataloader)

