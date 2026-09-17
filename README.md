# OCT CycleGAN

CycleGAN for unpaired image-to-image translation between **Normal** and **CNV (Choroidal Neovascularization)** retinal OCT images, using the [Kermany2018 dataset](https://www.kaggle.com/datasets/paultimothymooney/kermany2018).

## Project Structure

```
OCT-CycleGAN/
├── config.py          # Hyperparameters and data transforms
├── discriminator.py   # PatchGAN Discriminator
├── generator.py       # ResNet-based Generator
├── dataset.py         # RetinaOCTDataset (PyTorch Dataset)
├── utils.py           # Checkpoint save/load helpers
├── train.py           # Training loop + entry point
├── requirements.txt
└── README.md
```

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare the dataset

The data setup script (from the notebook) downloads the Kermany2018 dataset via `kagglehub` and organises it into the expected directory layout:

```
data/
├── train/
│   ├── normal/
│   └── cnv/
└── val/
    ├── normal/
    └── cnv/
```

Run it once before training:

```bash
python prepare_data.py
```

Or manually place your images in the directories above.

### 3. Configure hyperparameters

Edit `config.py` to adjust:

| Parameter        | Default | Description                        |
|------------------|---------|------------------------------------|
| `LEARNING_RATE`  | `1e-5`  | Adam optimizer learning rate       |
| `BATCH_SIZE`     | `1`     | Batch size (1 is standard for CycleGAN) |
| `NUM_EPOCHS`     | `10`    | Number of training epochs          |
| `LAMBDA_CYCLE`   | `10`    | Weight for cycle-consistency loss  |
| `LAMBDA_IDENTITY`| `0.0`   | Weight for identity loss           |
| `LOAD_MODEL`     | `False` | Resume from saved checkpoints      |
| `SAVE_MODEL`     | `True`  | Save checkpoints after each epoch  |

## Training

```bash
python train.py
```

During training the following folders are created automatically:

- `saved_images/` — fake normal/CNV images saved every 200 steps
- `saved_overlays/` — difference maps and red-channel overlays every 200 steps
- `saved_images_val/` — validation outputs saved every epoch

## Checkpoints

Four checkpoint files are saved after each epoch (if `SAVE_MODEL = True`):

| File                 | Contents                  |
|----------------------|---------------------------|
| `gen_normal.pth.tar` | Generator: CNV → Normal   |
| `gen_cnv.pth.tar`    | Generator: Normal → CNV   |
| `disc_normal.pth.tar`| Discriminator for Normal  |
| `disc_cnv.pth.tar`   | Discriminator for CNV     |

To resume training from checkpoints, set `LOAD_MODEL = True` in `config.py`.

## Results

Example outputs from the model (saved during training):

| Normal → CNV | CNV → Normal |
|:---:|:---:|
| ![Fake CNV](saved_images/cnv_0.png) | ![Fake Normal](saved_images/normal_0.png) |

| Difference map | Disease overlay |
|:---:|:---:|
| ![Difference map](saved_overlays/diff_map_0.png) | ![Disease overlay](saved_overlays/disease_overlay_0.png) |

## Architecture

- **Generator**: ResNet-based encoder-decoder with 9 residual blocks (256×256 input).
- **Discriminator**: PatchGAN (70×70 receptive field) with sigmoid output.
- **Loss**: MSE adversarial loss + L1 cycle-consistency loss + optional L1 identity loss.
- **Mixed precision**: `torch.amp.autocast` + `GradScaler` for faster GPU training.
