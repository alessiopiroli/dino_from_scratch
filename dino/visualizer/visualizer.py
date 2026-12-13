import torch

from dino.dataset.VOC_dataset import VOCDataset
from dino.model.vit_model import ViT
from dino.utils.misc import get_device, save_img_attn, setup_logging


class Visualizer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.state_dict_path = self.cfg.LOGGING.trained_model
        self.logger, self.writer, self.experiment_dir = setup_logging(self.cfg)
        self.build_model()
        self.dataset = VOCDataset(self.cfg, split="val")

    def build_model(self):
        self.device = get_device(self.logger)
        self.model = ViT(self.cfg).to(self.device)
        state_dict = torch.load(self.state_dict_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def visualize(self):
        for i in range(self.dataset.__len__()):
            image = self.dataset.__getitem__(i, visualize=True).unsqueeze(0)
            image = image.to(self.device)
            attn = self.model.forward(image, visualize=True)
            save_img_attn(image[0], attn, self.cfg.VIT.patch_size, self.cfg.LOGGING.media_dir, index=i + 1)
            print(f"Hello")
