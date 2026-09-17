import os
import gc
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torchvision.utils import save_image
from torch.utils.data import DataLoader

import config
from config import (
    DEVICE, TRAIN_DIR, VAL_DIR, LEARNING_RATE, BATCH_SIZE,
    LAMBDA_IDENTITY, LAMBDA_CYCLE, NUM_WORKERS, NUM_EPOCHS,
    LOAD_MODEL, SAVE_MODEL,
    CHECKPOINT_GEN_N, CHECKPOINT_GEN_C,
    CHECKPOINT_DISC_N, CHECKPOINT_DISC_C,
)
from discriminator import Discriminator
from generator import Generator
from dataset import RetinaOCTDataset
from utils import save_checkpoint, load_checkpoint


def val_fn(gen_N, gen_C, val_loader, epoch, folder="saved_images_val"):
    gen_N.eval()
    gen_C.eval()
    os.makedirs(folder, exist_ok=True)
    os.makedirs(os.path.join(folder, "overlays"), exist_ok=True)

    loop = tqdm(val_loader, leave=True, desc=f"Val Epoch {epoch}")

    with torch.no_grad():
        for idx, (normal, cnv) in enumerate(loop):
            normal = normal.to(DEVICE)
            cnv = cnv.to(DEVICE)

            # Generate fake images
            fake_normal = gen_N(cnv)
            fake_cnv = gen_C(normal)

            # Save sample images every 20 steps
            if idx % 20 == 0:
                save_image(fake_normal * 0.5 + 0.5, f"{folder}/epoch_{epoch}_normal_{idx}.png")
                save_image(fake_cnv * 0.5 + 0.5, f"{folder}/epoch_{epoch}_cnv_{idx}.png")

                # Overlay visualisation: highlight differences in red
                diff = torch.abs(cnv - fake_normal) / 2.0
                original_img = cnv * 0.5 + 0.5
                overlay = original_img.clone()

                overlay[:, 0, :, :] = torch.clamp(overlay[:, 0, :, :] + diff[:, 0, :, :] * 3.0, 0, 1)
                overlay[:, 1, :, :] = torch.clamp(overlay[:, 1, :, :] - diff[:, 0, :, :], 0, 1)
                overlay[:, 2, :, :] = torch.clamp(overlay[:, 2, :, :] - diff[:, 0, :, :], 0, 1)

                save_image(overlay, f"{folder}/overlays/epoch_{epoch}_overlay_{idx}.png")

    gen_N.train()
    gen_C.train()


def train_fn(disc_N, disc_C, gen_C, gen_N, loader, opt_disc, opt_gen, l1, mse, d_scaler, g_scaler):
    # N = Normal, C = CNV
    # gen_C: Generates CNV from Normal  (Normal -> CNV)
    # gen_N: Generates Normal from CNV  (CNV -> Normal)
    loop = tqdm(loader, leave=True)

    for idx, (normal, cnv) in enumerate(loop):
        normal = normal.to(DEVICE)
        cnv = cnv.to(DEVICE)

        # ── Train Discriminators ──────────────────────────────────────────────
        with torch.amp.autocast("cuda" if torch.cuda.is_available() else "cpu"):
            fake_normal = gen_N(cnv)
            D_N_real = disc_N(normal)
            D_N_fake = disc_N(fake_normal.detach())
            D_N_real_loss = mse(D_N_real, torch.ones_like(D_N_real))
            D_N_fake_loss = mse(D_N_fake, torch.zeros_like(D_N_fake))
            D_N_loss = D_N_real_loss + D_N_fake_loss

            fake_cnv = gen_C(normal)
            D_C_real = disc_C(cnv)
            D_C_fake = disc_C(fake_cnv.detach())
            D_C_real_loss = mse(D_C_real, torch.ones_like(D_C_real))
            D_C_fake_loss = mse(D_C_fake, torch.zeros_like(D_C_fake))
            D_C_loss = D_C_real_loss + D_C_fake_loss

            D_loss = (D_N_loss + D_C_loss) / 2

        opt_disc.zero_grad()
        d_scaler.scale(D_loss).backward()
        d_scaler.step(opt_disc)
        d_scaler.update()

        # ── Train Generators ──────────────────────────────────────────────────
        with torch.amp.autocast("cuda" if torch.cuda.is_available() else "cpu"):
            # Adversarial loss
            D_N_fake = disc_N(fake_normal)
            D_C_fake = disc_C(fake_cnv)
            loss_G_N = mse(D_N_fake, torch.ones_like(D_N_fake))
            loss_G_C = mse(D_C_fake, torch.ones_like(D_C_fake))

            # Cycle consistency loss
            cycle_cnv = gen_C(fake_normal)
            cycle_normal = gen_N(fake_cnv)
            cycle_cnv_loss = l1(cnv, cycle_cnv)
            cycle_normal_loss = l1(normal, cycle_normal)

            # Identity loss
            identity_cnv = gen_C(cnv)
            identity_normal = gen_N(normal)
            identity_cnv_loss = l1(cnv, identity_cnv)
            identity_normal_loss = l1(normal, identity_normal)

            G_loss = (
                loss_G_N
                + loss_G_C
                + cycle_cnv_loss * LAMBDA_CYCLE
                + cycle_normal_loss * LAMBDA_CYCLE
                + identity_cnv_loss * LAMBDA_IDENTITY
                + identity_normal_loss * LAMBDA_IDENTITY
            )

        opt_gen.zero_grad()
        g_scaler.scale(G_loss).backward()
        g_scaler.step(opt_gen)
        g_scaler.update()

        # Save sample images and overlays every 200 steps
        if idx % 200 == 0:
            save_image(fake_normal * 0.5 + 0.5, f"saved_images/normal_{idx}.png")
            save_image(fake_cnv * 0.5 + 0.5, f"saved_images/cnv_{idx}.png")

            # Overlay visualisation
            diff = torch.abs(cnv - fake_normal) / 2.0
            original_img = cnv * 0.5 + 0.5
            overlay = original_img.clone()

            overlay[:, 0, :, :] = torch.clamp(overlay[:, 0, :, :] + diff[:, 0, :, :] * 3.0, 0, 1)
            overlay[:, 1, :, :] = torch.clamp(overlay[:, 1, :, :] - diff[:, 0, :, :], 0, 1)
            overlay[:, 2, :, :] = torch.clamp(overlay[:, 2, :, :] - diff[:, 0, :, :], 0, 1)

            save_image(overlay, f"saved_overlays/disease_overlay_{idx}.png")
            save_image(diff, f"saved_overlays/diff_map_{idx}.png")

        loop.set_postfix(H_real=D_N_real_loss.item(), H_fake=D_N_fake_loss.item())


def main():
    gc.collect()
    torch.cuda.empty_cache()
    os.makedirs("saved_images", exist_ok=True)
    os.makedirs("saved_overlays", exist_ok=True)

    disc_N = Discriminator(in_channels=3).to(DEVICE)
    disc_C = Discriminator(in_channels=3).to(DEVICE)
    gen_N = Generator(img_channels=3, num_residuals=9).to(DEVICE)
    gen_C = Generator(img_channels=3, num_residuals=9).to(DEVICE)

    opt_disc = optim.Adam(
        list(disc_N.parameters()) + list(disc_C.parameters()),
        lr=LEARNING_RATE, betas=(0.5, 0.999)
    )
    opt_gen = optim.Adam(
        list(gen_N.parameters()) + list(gen_C.parameters()),
        lr=LEARNING_RATE, betas=(0.5, 0.999)
    )

    L1 = nn.L1Loss()
    mse = nn.MSELoss()

    if LOAD_MODEL:
        load_checkpoint(CHECKPOINT_GEN_N, gen_N, opt_gen, LEARNING_RATE)
        load_checkpoint(CHECKPOINT_GEN_C, gen_C, opt_gen, LEARNING_RATE)
        load_checkpoint(CHECKPOINT_DISC_N, disc_N, opt_disc, LEARNING_RATE)
        load_checkpoint(CHECKPOINT_DISC_C, disc_C, opt_disc, LEARNING_RATE)

    dataset = RetinaOCTDataset(
        root_normal=os.path.join(TRAIN_DIR, "normal"),
        root_cnv=os.path.join(TRAIN_DIR, "cnv"),
        transform=config.transforms,
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    val_dataset = RetinaOCTDataset(
        root_normal=os.path.join(VAL_DIR, "normal"),
        root_cnv=os.path.join(VAL_DIR, "cnv"),
        transform=config.val_transforms,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    g_scaler = torch.amp.GradScaler("cuda" if torch.cuda.is_available() else "cpu")
    d_scaler = torch.amp.GradScaler("cuda" if torch.cuda.is_available() else "cpu")

    for epoch in range(NUM_EPOCHS):
        train_fn(disc_N, disc_C, gen_C, gen_N, loader, opt_disc, opt_gen, L1, mse, d_scaler, g_scaler)

        # Validation at end of each epoch
        val_fn(gen_N, gen_C, val_loader, epoch)

        if SAVE_MODEL:
            save_checkpoint(gen_N, opt_gen, filename=CHECKPOINT_GEN_N)
            save_checkpoint(gen_C, opt_gen, filename=CHECKPOINT_GEN_C)
            save_checkpoint(disc_N, opt_disc, filename=CHECKPOINT_DISC_N)
            save_checkpoint(disc_C, opt_disc, filename=CHECKPOINT_DISC_C)


if __name__ == "__main__":
    main()
