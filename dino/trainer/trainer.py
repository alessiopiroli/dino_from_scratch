import copy

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dino.dataset.VOC_dataset import VOCDataset
from dino.loss.dino_loss import DinoLoss
from dino.model.vit_model import ViT
from dino.utils.misc import get_device, log_epoch, setup_logging


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.n_epochs = self.cfg.TRAINING.n_epochs
        self.batch_size = self.cfg.TRAINING.batch_size
        self.teacher_momentum = float(self.cfg.TRAINING.teacher_momentum)
        self.lr = float(self.cfg.TRAINING.lr)
        self.logger, self.writer, self.experiment_dir = setup_logging(self.cfg)
        self.build_models()
        self.optimizer = torch.optim.AdamW(self.student.parameters(), lr=self.lr)
        self.lr_scheduler = torch.optim.lr_scheduler.LinearLR(
            self.optimizer,
            start_factor=float(self.cfg.TRAINING.warmup_start) / self.lr,
            end_factor=1.0,
            total_iters=self.cfg.TRAINING.warmup_steps,
        )
        self.loss_fn = DinoLoss(self.cfg).to(self.device)
        self.build_dataloaders()

        self.training_steps = 1
        self.validation_steps = 1

    def build_models(self):
        self.device = get_device(self.logger)
        self.student = ViT(self.cfg).to(self.device)
        self.teacher = copy.deepcopy(self.student)

        for param in self.teacher.parameters():
            param.requires_grad = False

    def build_dataloaders(self):
        if self.cfg.DATA.dataset == "VOC0712":
            self.train_dataset = VOCDataset(self.cfg, split="train")
            self.val_dataset = VOCDataset(self.cfg, split="val")
        else:
            raise ValueError(f"{self.cfg.DATA.dataset} is not a valid dataset name")

        self.train_loader = DataLoader(self.train_dataset, self.batch_size, shuffle=True)
        self.val_loader = DataLoader(self.val_dataset, self.batch_size, shuffle=False)

    def train(self):
        for epoch in range(self.n_epochs):
            train_loss = self.train_one_epoch(epoch)
            val_loss = self.validate_one_epoch(epoch)

            log_epoch(
                self.logger,
                self.writer,
                epoch,
                self.n_epochs,
                train_loss,
                val_loss,
                self.experiment_dir,
                self.student,
            )

    def train_one_epoch(self, epoch):
        self.student.train()
        total_loss = 0.0

        pbar = tqdm(self.train_loader, desc=f"Trainin epoch {epoch+1}")
        for xt1, xt2, xs1, xs2 in pbar:
            self.optimizer.zero_grad()
            xt1, xt2, xs1, xs2 = xt1.to(self.device), xt2.to(self.device), xs1.to(self.device), xs2.to(self.device)

            t1, t2 = self.teacher(xt1), self.teacher(xt2)
            s1, s2, s3, s4 = self.student(xt1), self.student(xt2), self.student(xs1), self.student(xs2)

            loss = self.loss_fn(t1, t2, s1, s2, s3, s4)
            loss.backward()
            self.optimizer.step()
            self.lr_scheduler.step()
            total_loss += loss.item()

            with torch.no_grad():
                for param_t, param_s in zip(self.teacher.parameters(), self.student.parameters()):
                    param_t.mul_(self.teacher_momentum).add_(param_s, alpha=1 - self.teacher_momentum)

            self.writer.add_scalar("Training-Step-Loss", loss.item(), self.training_steps)
            self.training_steps += 1

        return total_loss / len(self.train_loader)

    def validate_one_epoch(self, epoch):
        self.student.eval()
        pbar = tqdm(self.val_loader, desc=f"Validating epoch {epoch+1}")
        total_loss = 0.0

        with torch.no_grad():
            for xt1, xt2, xs1, xs2 in pbar:
                xt1, xt2, xs1, xs2 = xt1.to(self.device), xt2.to(self.device), xs1.to(self.device), xs2.to(self.device)

                t1, t2 = self.teacher(xt1), self.teacher(xt2)
                s1, s2, s3, s4 = self.student(xt1), self.student(xt2), self.student(xs1), self.student(xs2)

                loss = self.loss_fn(t1, t2, s1, s2, s3, s4, train=False)
                total_loss += loss.item()

                self.writer.add_scalar("Validation-Step-Loss", loss.item(), self.validation_steps)

                self.validation_steps += 1

            return total_loss / len(self.val_loader)
