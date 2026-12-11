from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from dino.utils.augmentations import base_transform, student_transform, teacher_transform_1, teacher_transform_2
from dino.utils.misc import get_filenames, get_filepaths


class VOCDataset(Dataset):
    def __init__(self, cfg, split="train"):
        self.cfg = cfg
        self.split = split
        self.root_dir = Path(self.cfg.DATA.root_dir)
        self.image_dir_07 = Path("VOC0712/VOC_dataset/VOCdevkit/VOC2007/JPEGImages")
        self.image_dir_12 = Path("VOC0712/VOC_dataset/VOCdevkit/VOC2012/JPEGImages")

        if self.split not in ["train", "val"]:
            raise ValueError(f"Please choose a correct split")

        if self.split == "train":
            self.filenames_07_file = Path.joinpath(
                self.root_dir, Path("VOC0712/VOC_dataset/VOCdevkit/VOC2007/ImageSets/Main/trainval.txt")
            )
            self.filenames_12_file = Path.joinpath(
                self.root_dir, Path("VOC0712/VOC_dataset/VOCdevkit/VOC2012/ImageSets/Main/trainval.txt")
            )

            self.filenames_07 = get_filenames(self.filenames_07_file)
            self.filenames_12 = get_filenames(self.filenames_12_file)

            self.filepaths_07 = get_filepaths(self.filenames_07, self.image_dir_07, self.root_dir)
            self.filepaths_12 = get_filepaths(self.filenames_12, self.image_dir_12, self.root_dir)

            self.filepaths = [*self.filepaths_07, *self.filepaths_12]
        else:
            self.filenames_file = Path.joinpath(
                self.root_dir, Path("VOC0712/VOC_dataset/VOCdevkit/VOC2007/ImageSets/Main/test.txt")
            )
            self.filenames = get_filenames(self.filenames_file)
            self.filepaths = get_filepaths(self.filenames, self.image_dir_07, self.root_dir)

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        image_path = self.filepaths[idx]
        image = Image.open(image_path).convert("RGB")

        original = base_transform(image)
        t1 = teacher_transform_1(image)
        t2 = teacher_transform_2(image)
        s1 = student_transform(image)
        s2 = student_transform(image)
        s3 = student_transform(image)
        s4 = student_transform(image)

        return original, t1, t2, s1, s2, s3, s4
