import pytest
import torch

from dino.model.vit_model import AttentionHead, Head, ImagePatcher, ViT, ViTEncoder
from dino.utils.misc import load_config


@pytest.fixture
def cfg():
    cfg = load_config("dino/config/dino_config.yaml")
    return cfg


@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("img_size", [64, 96, 128, 224])
@pytest.mark.parametrize("patch_size", [8, 16, 32])
def test_image_patcher(cfg, bs, img_size, patch_size):
    cfg.VIT.patch_size = patch_size
    n_patches = (img_size // patch_size) ** 2
    D = cfg.VIT.embed_dim

    x = torch.randn(bs, 3, img_size, img_size)
    image_patcher = ImagePatcher(cfg)
    out = image_patcher(x)

    assert out.shape == (bs, n_patches + 1, D)


@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("img_size", [64, 96, 128, 192, 224])
@pytest.mark.parametrize("patch_size", [8, 16, 32])
def test_attn_head(cfg, bs, img_size, patch_size):
    cfg.VIT.patch_size = patch_size
    n_patches = (img_size // patch_size) ** 2
    D = cfg.VIT.embed_dim
    n_heads = cfg.VIT.n_heads

    x = torch.randn(bs, n_patches + 1, D)
    attention_head = AttentionHead(cfg)
    out = attention_head(x)

    assert out.shape == (bs, n_patches + 1, D // n_heads)


@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("img_size", [64, 96, 128, 192, 224])
@pytest.mark.parametrize("patch_size", [8, 16, 32])
@pytest.mark.parametrize("embed_dim", [64, 128, 192, 256])
def test_vit_encoder(cfg, bs, img_size, patch_size, embed_dim):
    cfg.VIT.patch_size = patch_size
    cfg.VIT.embed_dim = embed_dim
    n_patches = (img_size // patch_size) ** 2

    x = torch.randn(bs, n_patches + 1, embed_dim)
    vit_encoder = ViTEncoder(cfg)
    out = vit_encoder(x)

    assert out.shape == x.shape


@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("img_size", [64, 96, 128, 192, 224])
@pytest.mark.parametrize("patch_size", [8, 16, 32])
@pytest.mark.parametrize("embed_dim", [64, 128, 192, 256])
def test_head(cfg, bs, img_size, patch_size, embed_dim):
    cfg.VIT.patch_size = patch_size
    cfg.VIT.embed_dim = embed_dim
    n_patches = (img_size // patch_size) ** 2
    n_logits = cfg.VIT.n_logits

    x = torch.randn(bs, n_patches + 1, embed_dim)
    head = Head(cfg)
    out = head(x)

    assert out.shape == (bs, n_logits)


@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("img_size", [64, 96, 128, 192, 224])
@pytest.mark.parametrize("patch_size", [8, 16, 32])
@pytest.mark.parametrize("embed_dim", [64, 128, 192, 256])
def test_vit(cfg, bs, img_size, patch_size, embed_dim):
    cfg.VIT.patch_size = patch_size
    cfg.VIT.embed_dim = embed_dim
    n_logits = cfg.VIT.n_logits

    x = torch.randn(bs, 3, img_size, img_size)
    vit = ViT(cfg)
    out = vit(x)

    assert out.shape == (bs, n_logits)
