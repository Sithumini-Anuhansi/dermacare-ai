"""Image transforms for the skin dataset (requires torchvision).

Transforms are applied on the fly when an image is loaded. Original image files are never modified
and no processed copies are written to disk.
"""

from torchvision import transforms as T

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _to_rgb(img):
    return img.convert("RGB")


def get_eval_transform(image_size: int = IMAGE_SIZE) -> T.Compose:
    """Deterministic preprocessing for validation, test and inference."""
    return T.Compose(
        [
            T.Lambda(_to_rgb),
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def get_train_transform(image_size: int = IMAGE_SIZE) -> T.Compose:
    """Random augmentation for the training split only.

    Dermoscopic images have no canonical orientation, so flips and rotations are label-preserving.
    Colour jitter is kept mild because colour is diagnostically relevant.
    """
    return T.Compose(
        [
            T.Lambda(_to_rgb),
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(degrees=20),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
