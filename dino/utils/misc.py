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


def get_device(logger):
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    logger.info(f"Device: {device}")

    return device


def log_epoch(logger, writer, epoch, n_epochs, train_loss, val_loss, experiment_dir, model):
    logger.info(f"Epoch {epoch+1}/{n_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    writer.add_scalars("loss", {"train": train_loss, "validation": val_loss}, epoch + 1)

    save_path = os.path.join(experiment_dir, f"model_epoch_{epoch+1}.pth")
    torch.save(model.state_dict(), save_path)


def save_img_attn(image, attn, patch_size, output_dir, index):
    from matplotlib.image import imsave
    from numpy.ma import masked_invalid
    from PIL import Image

    image = image.detach().float().cpu()
    height, width = image.shape[-2:]
    grid_h = height // patch_size
    grid_w = width // patch_size
    patch_grid = attn.detach().float().cpu().reshape(grid_h, grid_w)
    heatmap = torch.nn.functional.interpolate(patch_grid[None, None], scale_factor=patch_size, mode="nearest")[0, 0]

    heatmap = torch.nn.functional.pad(
        heatmap, (0, width - heatmap.shape[1], 0, height - heatmap.shape[0]), value=float("nan")
    )

    mean = image.new_tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = image.new_tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    rgb_image = (image * std + mean).clamp(0, 1)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{index:05d}.png"
    image_png = ToPILImage()(rgb_image)
    image_png.save(output_dir / f"image_{suffix}")
    attn_path = output_dir / f"attn_{suffix}"
    imsave(attn_path, masked_invalid(heatmap.numpy()), cmap="viridis")

    side_by_side = Image.new("RGBA", (2 * width, height))
    side_by_side.paste(image_png, (0, 0))
    with Image.open(attn_path) as attn_png:
        side_by_side.paste(attn_png, (width, 0))
    side_by_side.save(output_dir / f"side_by_side_{suffix}")
