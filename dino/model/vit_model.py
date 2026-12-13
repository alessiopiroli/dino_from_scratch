import torch
import torch.nn as nn


class ViT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_blocks = self.cfg.VIT.n_blocks
        self.embed_dim = self.cfg.VIT.embed_dim

        self.image_patcher = ImagePatcher(self.cfg)
        self.encoders = nn.ModuleList([ViTEncoder(self.cfg) for _ in range(self.n_blocks)])
        self.layernorm = nn.LayerNorm(self.embed_dim)
        self.head = Head(cfg)

    def forward(self, x, visualize=False):
        x = self.image_patcher(x)

        if visualize:
            for encoder in self.encoders[:-1]:
                x = encoder(x)

            x = self.encoders[-1].layernorm1(x)
            head = self.encoders[-1].attn_heads[0]

            Q = head.query(x)
            K = head.key(x)

            attn = (Q @ torch.transpose(K, dim0=-2, dim1=-1)) / (head.out_dim**0.5)
            attn = torch.softmax(attn, dim=-1)

            return attn[:, 0, 1:]

        for encoder in self.encoders:
            x = encoder(x)

        x = self.layernorm(x)
        x = self.head(x)

        return x


class ImagePatcher(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.img_size = self.cfg.VIT.img_size
        self.patch_size = self.cfg.VIT.patch_size
        self.embed_dim = self.cfg.VIT.embed_dim

        self.lin_in = (self.patch_size**2) * 3
        self.lin_out = self.cfg.VIT.embed_dim

        self.unfold = nn.Unfold(kernel_size=self.patch_size, stride=self.patch_size)
        self.linear_proj = nn.Linear(self.lin_in, self.lin_out)
        self.class_token = nn.Parameter(torch.randn(1, 1, self.lin_out) * 0.02)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, ((self.img_size // self.patch_size) ** 2) + 1, self.lin_out) * 0.02
        )

    def interpolate_pos_embedding(self, x_n_patches):
        cls_pos_emb = self.pos_embedding[:, :1, :]
        to_interpolate = self.pos_embedding[:, 1:, :]
        orig_side_len = int(to_interpolate.shape[1] ** 0.5)
        to_interpolate = torch.reshape(
            to_interpolate, (to_interpolate.shape[0], orig_side_len, orig_side_len, to_interpolate.shape[-1])
        )
        to_interpolate = to_interpolate.permute(0, 3, 1, 2)
        new_side_len = int((x_n_patches - 1) ** 0.5)
        interpolated = nn.functional.interpolate(to_interpolate, (new_side_len, new_side_len), mode="bicubic")
        interpolated = interpolated.permute(0, 2, 3, 1).flatten(1, 2)

        return torch.cat([cls_pos_emb, interpolated], dim=-2)

    def forward(self, x):
        x = self.unfold(x).transpose(-2, -1)
        x = self.linear_proj(x)
        class_token = self.class_token.expand(x.shape[0], -1, -1)
        x = torch.cat([class_token, x], dim=-2)
        exp_n_patches = (self.img_size // self.patch_size) ** 2
        if x.shape[1] - 1 == exp_n_patches:
            x = x + self.pos_embedding
        else:
            x = x + self.interpolate_pos_embedding(x.shape[1])

        return x


class AttentionHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_dim = self.cfg.VIT.embed_dim
        self.n_heads = self.cfg.VIT.n_heads
        self.out_dim = self.embed_dim // self.n_heads

        self.query = nn.Linear(self.embed_dim, self.out_dim)
        self.key = nn.Linear(self.embed_dim, self.out_dim)
        self.value = nn.Linear(self.embed_dim, self.out_dim)

    def forward(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        attn = (Q @ torch.transpose(K, dim0=-2, dim1=-1)) / (self.out_dim**0.5)
        attn = torch.softmax(attn, dim=-1)
        attn = attn @ V

        return attn


class ViTEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.n_heads = self.cfg.VIT.n_heads
        self.embed_dim = self.cfg.VIT.embed_dim

        self.layernorm1 = nn.LayerNorm(self.embed_dim)
        self.layernorm2 = nn.LayerNorm(self.embed_dim)
        self.attn_heads = nn.ModuleList([AttentionHead(self.cfg) for _ in range(self.n_heads)])
        self.attn_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim * 4), nn.GELU(), nn.Linear(self.embed_dim * 4, self.embed_dim)
        )

    def forward(self, x):
        x_norm = self.layernorm1(x)
        attn_out = torch.cat([head(x_norm) for head in self.attn_heads], dim=-1)
        x = self.attn_proj(attn_out) + x
        x_norm = self.layernorm2(x)
        x = self.mlp(x_norm) + x

        return x


class Head(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed_dim = self.cfg.VIT.embed_dim
        self.head_dim = self.cfg.VIT.head_dim
        self.n_logits = self.cfg.VIT.n_logits

        self.sequence = nn.Sequential(
            nn.Linear(self.embed_dim, self.head_dim),
            nn.GELU(),
            nn.Linear(self.head_dim, self.head_dim),
            nn.GELU(),
            nn.Linear(self.head_dim, self.embed_dim),
        )
        self.wn_linear = nn.utils.parametrizations.weight_norm(nn.Linear(self.embed_dim, self.n_logits, bias=False))

        scale = self.wn_linear.parametrizations.weight.original0
        nn.init.ones_(scale)
        scale.requires_grad_(False)

    def forward(self, x):
        x = self.sequence(x[:, 0, :])
        x = nn.functional.normalize(x, p=2, dim=-1)
        x = self.wn_linear(x)

        return x
