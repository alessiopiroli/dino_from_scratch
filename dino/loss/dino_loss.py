import torch
import torch.nn as nn


class DinoLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.teacher_temp = float(self.cfg.LOSS.teacher_temp)
        self.student_temp = float(self.cfg.LOSS.student_temp)
        self.C_momentum = float(self.cfg.LOSS.momentum)
        self.n_logits = self.cfg.VIT.n_logits
        self.C = nn.parameter.Buffer(torch.zeros(1, self.n_logits))

    def H(self, t, s):
        t = torch.softmax((t - self.C) / self.teacher_temp, dim=-1)
        s = torch.log_softmax((s / self.student_temp), dim=-1)
        loss = -(t * s).sum(dim=-1).mean(dim=0)

        return loss

    def update_center(self, t):
        with torch.no_grad():
            self.C = self.C_momentum * self.C + (1 - self.C_momentum) * (t.mean(dim=0))

    def forward(self, t1, t2, s1, s2, s3, s4, train=True):
        loss = self.H(t1, s2) + self.H(t1, s3) + self.H(t1, s4) + self.H(t2, s1) + self.H(t2, s3) + self.H(t2, s4)
        loss = loss / 6.0

        if train:
            self.update_center(torch.cat([t1, t2], dim=0))

        return loss
