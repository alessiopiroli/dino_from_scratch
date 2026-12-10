import logging
import os
import time
from pathlib import Path

import torch
import yaml
from easydict import EasyDict as edict
from torch.utils.tensorboard import SummaryWriter
from torchvision.transforms import ToPILImage


def load_config(config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return edict(config)


def setup_logging(config):
    base_dir = config.LOGGING.logging_dir
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    experiment_dir = os.path.join(base_dir, f"exp_{timestamp}")
    os.makedirs(experiment_dir, exist_ok=True)

    log_file = os.path.join(experiment_dir, "log.log")
    logger = logging.getLogger("logger")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        fh = logging.FileHandler(log_file, mode="a")
        formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    tb_dir = os.path.join(experiment_dir, "tensorboard")
    os.makedirs(tb_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=tb_dir)

    logger.info(f"Experiment logs saved to: {experiment_dir}")

    return logger, writer, experiment_dir


def get_filenames(path):
    with open(path, "r") as f:
        image_names = f.read().split()

    return image_names


def get_filepaths(filenames, folder_path, root):
    filepaths = []
    ext = ".jpg"

    for filename in filenames:
        filepath = Path.joinpath(root, folder_path, filename).with_suffix(ext)

        if not filepath.exists():
            raise ValueError(f"Image path {filepath} does not exist")

        filepaths.append(filepath)

    return filepaths


def visualize_img(imgs):
    s = torch.Tensor([0.229, 0.224, 0.225]).unsqueeze(-1).unsqueeze(-1)
    m = torch.Tensor([0.485, 0.456, 0.406]).unsqueeze(-1).unsqueeze(-1)

    for img in imgs:
        img.mul_(s).add_(m)
        ToPILImage()(img).show()
