from torchvision import transforms
from torchvision.transforms import InterpolationMode

from dino.utils.misc import load_config

cfg = load_config("dino/config/dino_config.yaml")

teacher_transform_1 = transforms.Compose(
    [
        transforms.RandomResizedCrop(
            size=(cfg.AUGMENTATIONS.TEACHER_1.CROP.img_size, cfg.AUGMENTATIONS.TEACHER_1.CROP.img_size),
            scale=(cfg.AUGMENTATIONS.TEACHER_1.CROP.scale_min, cfg.AUGMENTATIONS.TEACHER_1.CROP.scale_max),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=cfg.AUGMENTATIONS.TEACHER_1.HORIZONTAL_FLIP.probability),
        transforms.RandomApply(
            [
                transforms.ColorJitter(
                    brightness=cfg.AUGMENTATIONS.TEACHER_1.COLOR_JITTER.brightness,
                    contrast=cfg.AUGMENTATIONS.TEACHER_1.COLOR_JITTER.contrast,
                    saturation=cfg.AUGMENTATIONS.TEACHER_1.COLOR_JITTER.saturation,
                    hue=cfg.AUGMENTATIONS.TEACHER_1.COLOR_JITTER.hue,
                )
            ],
            p=cfg.AUGMENTATIONS.TEACHER_1.COLOR_JITTER.probability,
        ),
        transforms.RandomGrayscale(p=cfg.AUGMENTATIONS.TEACHER_1.GRAYSCALE.probability),
        transforms.GaussianBlur(
            kernel_size=cfg.AUGMENTATIONS.TEACHER_1.BLUR.kernel_size,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)


teacher_transform_2 = transforms.Compose(
    [
        transforms.RandomResizedCrop(
            size=(cfg.AUGMENTATIONS.TEACHER_2.CROP.img_size, cfg.AUGMENTATIONS.TEACHER_2.CROP.img_size),
            scale=(cfg.AUGMENTATIONS.TEACHER_2.CROP.scale_min, cfg.AUGMENTATIONS.TEACHER_2.CROP.scale_max),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=cfg.AUGMENTATIONS.TEACHER_2.HORIZONTAL_FLIP.probability),
        transforms.RandomApply(
            [
                transforms.ColorJitter(
                    brightness=cfg.AUGMENTATIONS.TEACHER_2.COLOR_JITTER.brightness,
                    contrast=cfg.AUGMENTATIONS.TEACHER_2.COLOR_JITTER.contrast,
                    saturation=cfg.AUGMENTATIONS.TEACHER_2.COLOR_JITTER.saturation,
                    hue=cfg.AUGMENTATIONS.TEACHER_2.COLOR_JITTER.hue,
                )
            ],
            p=cfg.AUGMENTATIONS.TEACHER_2.COLOR_JITTER.probability,
        ),
        transforms.RandomGrayscale(p=cfg.AUGMENTATIONS.TEACHER_2.GRAYSCALE.probability),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=cfg.AUGMENTATIONS.TEACHER_2.BLUR.kernel_size)],
            p=cfg.AUGMENTATIONS.TEACHER_2.BLUR.probability,
        ),
        transforms.RandomSolarize(
            threshold=cfg.AUGMENTATIONS.TEACHER_2.SOLARIZATION.threshold,
            p=cfg.AUGMENTATIONS.TEACHER_2.SOLARIZATION.probability,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)

student_transform = transforms.Compose(
    [
        transforms.RandomResizedCrop(
            size=(cfg.AUGMENTATIONS.STUDENT.CROP.img_size, cfg.AUGMENTATIONS.STUDENT.CROP.img_size),
            scale=(cfg.AUGMENTATIONS.STUDENT.CROP.scale_min, cfg.AUGMENTATIONS.STUDENT.CROP.scale_max),
            interpolation=InterpolationMode.BICUBIC,
        ),
        transforms.RandomHorizontalFlip(p=cfg.AUGMENTATIONS.STUDENT.HORIZONTAL_FLIP.probability),
        transforms.RandomApply(
            [
                transforms.ColorJitter(
                    brightness=cfg.AUGMENTATIONS.STUDENT.COLOR_JITTER.brightness,
                    contrast=cfg.AUGMENTATIONS.STUDENT.COLOR_JITTER.contrast,
                    saturation=cfg.AUGMENTATIONS.STUDENT.COLOR_JITTER.saturation,
                    hue=cfg.AUGMENTATIONS.STUDENT.COLOR_JITTER.hue,
                )
            ],
            p=cfg.AUGMENTATIONS.STUDENT.COLOR_JITTER.probability,
        ),
        transforms.RandomGrayscale(p=cfg.AUGMENTATIONS.STUDENT.GRAYSCALE.probability),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=cfg.AUGMENTATIONS.STUDENT.BLUR.kernel_size)],
            p=cfg.AUGMENTATIONS.STUDENT.BLUR.probability,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)


base_transform = transforms.Compose(
    [
        transforms.Resize((cfg.AUGMENTATIONS.BASE.img_size, cfg.AUGMENTATIONS.BASE.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ]
)
