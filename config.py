import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Mixed precision (autocast + GradScaler) only helps on CUDA. On CPU the bfloat16
# autocast path gives no speedup and can crash, so enable AMP only on GPU.
USE_AMP = torch.cuda.is_available()
TRAIN_DIR = "data/train"
VAL_DIR = "data/val"
LEARNING_RATE = 1e-5
BATCH_SIZE = 1
LAMBDA_IDENTITY = 0.0
LAMBDA_CYCLE = 10
NUM_WORKERS = 4
NUM_EPOCHS = 10
LOAD_MODEL = False
SAVE_MODEL = True
CHECKPOINT_GEN_N = "gen_normal.pth.tar"
CHECKPOINT_GEN_C = "gen_cnv.pth.tar"
CHECKPOINT_DISC_N = "disc_normal.pth.tar"
CHECKPOINT_DISC_C = "disc_cnv.pth.tar"

# Training transforms (with augmentation)
transforms = A.Compose(
    [
        A.Resize(width=256, height=256),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255),
        ToTensorV2(),
    ]
)

# Validation transforms (no augmentation / flipping)
val_transforms = A.Compose(
    [
        A.Resize(width=256, height=256),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255),
        ToTensorV2(),
    ]
)
