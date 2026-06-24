import datetime
import argparse
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import tqdm

try:
    from loguru import logger
except ImportError:
    import logging

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

PACKAGE_DIR = Path(__file__).resolve().parent
MODEL_DIR = PACKAGE_DIR / "model"
for path in [PACKAGE_DIR, MODEL_DIR]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import models
from config import MODALITY_IN_CHANNELS, MODALITY_TYPES, PATH_TO_PROCESSED_DATA
from dataset import EventDataset as Dataset


def parse_modality_types(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [item.strip() for item in value.split(",") if item.strip()]


def build_encoder(modality_type, device):
    if modality_type not in MODALITY_IN_CHANNELS:
        raise ValueError(f'Unsupported modality type "{modality_type}"')
    model = models.EffNet(
        in_channel=MODALITY_IN_CHANNELS[modality_type],
        stride=2,
        dilation=1,
    )
    model.fc = torch.nn.Linear(model.fc.in_features, 512)
    if device.type == "cuda":
        model = torch.nn.DataParallel(model)
    return model.to(device)


def validate_modalities(modality_types):
    unknown = [item for item in modality_types if item not in MODALITY_TYPES]
    if unknown:
        raise ValueError(
            f"Unknown modality types: {unknown}. Expected values from {MODALITY_TYPES}."
        )
    if len(modality_types) < 2:
        raise ValueError("At least two modalities are required for contrastive pretraining.")


def resolve_device(device):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but torch.cuda.is_available() is False. "
            "Install a CUDA-enabled PyTorch build or use --device cpu."
        )
    return resolved


def contrastive_pair(logits, labels):
    loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
    correct = (torch.argmax(logits, dim=1) == labels).sum().item()
    return loss, correct


def accuracy_values(mode, num_targets, total_correct, total_pairs):
    if mode == "pairwise":
        values = []
        for i in range(num_targets):
            for j in range(i + 1, num_targets):
                denom = total_pairs[i, j] + total_pairs[j, i]
                values.append(
                    0.0
                    if denom == 0
                    else 100 * (total_correct[i, j] + total_correct[j, i]) / denom
                )
        return values

    values = []
    for i in range(num_targets):
        denom = total_pairs[i, 0] + total_pairs[i, 1]
        values.append(
            0.0
            if denom == 0
            else 100 * (total_correct[i, 0] + total_correct[i, 1]) / denom
        )
    return values


def train(
    dataset_dir,
    dataset_file,
    batch_size,
    num_workers,
    weight_decay,
    lr,
    lr_step_period,
    epochs,
    mode,
    modality_types,
    device,
    progress_unit,
):
    validate_modalities(modality_types)
    if dataset_dir is None:
        dataset_dir = PATH_TO_PROCESSED_DATA

    dataset_file_prefix = dataset_file.rsplit(".", 1)[0]
    modality_types_string = "_".join(modality_types)
    output = os.path.join(
        dataset_dir,
        "outputs",
        f"output_{mode}_{dataset_file_prefix}_lr_{lr}_lr_sp_{lr_step_period}_wd_{weight_decay}_bs_{batch_size}_{modality_types_string}",
    )
    os.makedirs(output, exist_ok=True)

    temperature = torch.nn.Parameter(torch.as_tensor(0.0))
    device = resolve_device(device)

    logger.info(f"modality_types: {modality_types}")
    logger.info(f"Path to dataset: {dataset_dir}")
    logger.info(f"Path to output: {output}")
    logger.info(f"Training Model: {mode}")
    logger.info(f"Device: {device}")
    logger.info(f"Batch Size: {batch_size}; Number of Workers: {num_workers}")
    logger.info(f"Progress Unit: {progress_unit}")
    logger.info(f"Weight Decay: {weight_decay}; Learning Rate: {lr}; Learning Step Period: {lr_step_period}")

    num_targets = len(modality_types)
    ij = tuple(
        pair
        for i in range(num_targets)
        for j in range(i + 1, num_targets)
        for pair in ((i, j), (j, i))
    )

    start = time.time()
    path_to_dataset = os.path.join(dataset_dir, dataset_file)
    dataset = {
        split: Dataset(path_to_dataset, split=split, modality_type=modality_types)
        for split in ["pretrain", "valid"]
    }
    logger.info(f"Dataset loaded in {time.time() - start:.1f} seconds")

    model_dict = {
        modality_type: build_encoder(modality_type, device)
        for modality_type in modality_types
    }

    optim_params = []
    for model in model_dict.values():
        optim_params += list(model.parameters())
    optim_params.append(temperature)

    optim = torch.optim.SGD(
        optim_params,
        lr=lr,
        momentum=0.9,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optim,
        math.inf if lr_step_period is None else lr_step_period,
    )

    epoch_resume = 0
    best_loss = math.inf
    checkpoint_path = os.path.join(output, "checkpoint.pt")
    if os.path.isfile(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        for model_key, model in model_dict.items():
            model.load_state_dict(checkpoint[f"{model_key}_state_dict"])
        with torch.no_grad():
            temperature.fill_(checkpoint["temperature"])
        optim.load_state_dict(checkpoint["optim_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_dict"])
        epoch_resume = checkpoint["epoch"] + 1
        best_loss = checkpoint["best_loss"]
        logger.info(f"Resuming from epoch {epoch_resume}")
    else:
        logger.info("Starting from scratch")

    os.makedirs(os.path.join(output, "log"), exist_ok=True)
    log_path = os.path.join(
        output,
        "log",
        "{}.tsv".format(datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")),
    )
    with open(log_path, "w", encoding="utf-8") as f:
        f.write("Epoch\tSplit\tTotal Loss\t")
        if mode == "pairwise":
            f.write("".join(f"{modality_types[i]}-{modality_types[j]} Loss\t" for (i, j) in ij))
            f.write("".join(f"{modality_types[i]}-{modality_types[j]} Accuracy\t" for (i, j) in ij))
        else:
            f.write("".join(f"{modality_types[i]}-other Loss\tother-{modality_types[i]} Loss\t" for i in range(num_targets)))
            f.write("".join(f"{modality_types[i]}-other Accuracy\tother-{modality_types[i]} Accuracy\t" for i in range(num_targets)))
        f.write("Temperature\n")
        f.flush()

        for epoch in range(epoch_resume, epochs):
            last_split_loss = math.inf
            for split in ["pretrain", "valid"]:
                logger.info(f"Epoch: {epoch}; Split: {split}")
                dataloader = torch.utils.data.DataLoader(
                    dataset[split],
                    batch_size=batch_size,
                    num_workers=num_workers,
                    shuffle=(split == "pretrain"),
                    drop_last=False,
                )

                for model in model_dict.values():
                    model.train(split == "pretrain")

                total_loss = 0.0
                if mode == "pairwise":
                    total_pairwise_loss = np.zeros((num_targets, num_targets), dtype=float)
                    total_correct = np.zeros((num_targets, num_targets), dtype=int)
                    total_pairs = np.zeros((num_targets, num_targets), dtype=int)
                else:
                    total_pairwise_loss = np.zeros((num_targets, 2), dtype=float)
                    total_correct = np.zeros((num_targets, 2), dtype=int)
                    total_pairs = np.zeros((num_targets, 2), dtype=int)
                total_n = 0

                show_batch_progress = progress_unit == "batch"
                pbar = tqdm.tqdm(total=len(dataloader)) if show_batch_progress else None
                try:
                    with torch.set_grad_enabled(split == "pretrain"):
                        for batch in dataloader:
                            modality_batch = {
                                modality: tensor.to(device, dtype=torch.float)
                                for modality, tensor in zip(modality_types, batch)
                            }
                            batch_n = next(iter(modality_batch.values())).shape[0]
                            emb = [
                                torch.nn.functional.normalize(
                                    model_dict[modality](modality_batch[modality]),
                                    dim=1,
                                )
                                for modality in modality_types
                            ]

                            if mode == "pairwise":
                                loss = torch.as_tensor(0.0, device=device)
                                pairwise_loss = np.zeros((num_targets, num_targets), dtype=float)
                                correct = np.zeros((num_targets, num_targets), dtype=int)
                                pairs = np.zeros((num_targets, num_targets), dtype=int)

                                for i in range(num_targets):
                                    for j in range(i + 1, num_targets):
                                        logits = torch.matmul(emb[i], emb[j].transpose(0, 1)) * torch.exp(temperature)
                                        labels = torch.arange(logits.shape[0], device=device)

                                        l, c = contrastive_pair(logits, labels)
                                        loss = loss + l
                                        pairwise_loss[i, j] = l.item()
                                        correct[i, j] = c
                                        pairs[i, j] = batch_n

                                        l, c = contrastive_pair(logits.transpose(0, 1), labels)
                                        loss = loss + l
                                        pairwise_loss[j, i] = l.item()
                                        correct[j, i] = c
                                        pairs[j, i] = batch_n
                                loss = loss / max(len(ij), 1)
                            else:
                                loss = torch.as_tensor(0.0, device=device)
                                pairwise_loss = np.zeros((num_targets, 2), dtype=float)
                                correct = np.zeros((num_targets, 2), dtype=int)
                                pairs = np.zeros((num_targets, 2), dtype=int)

                                for i in range(num_targets):
                                    other_emb = torch.stack(
                                        [emb[j] for j in list(range(i)) + list(range(i + 1, num_targets))]
                                    ).mean(0)
                                    logits = torch.matmul(emb[i], other_emb.transpose(0, 1)) * torch.exp(temperature)
                                    labels = torch.arange(logits.shape[0], device=device)

                                    l, c = contrastive_pair(logits, labels)
                                    loss = loss + l
                                    pairwise_loss[i, 0] = l.item()
                                    correct[i, 0] = c
                                    pairs[i, 0] = batch_n

                                    l, c = contrastive_pair(logits.transpose(0, 1), labels)
                                    loss = loss + l
                                    pairwise_loss[i, 1] = l.item()
                                    correct[i, 1] = c
                                    pairs[i, 1] = batch_n
                                loss = loss / (num_targets * 2)

                            total_loss += loss.item()
                            total_pairwise_loss += pairwise_loss
                            total_correct += correct
                            total_n += batch_n
                            total_pairs += pairs

                            batch_loss = loss / batch_n
                            if split == "pretrain":
                                optim.zero_grad()
                                batch_loss.backward()
                                optim.step()

                            if temperature < 0:
                                with torch.no_grad():
                                    temperature.fill_(0)

                            if show_batch_progress:
                                acc_values = accuracy_values(
                                    mode,
                                    num_targets,
                                    total_correct,
                                    total_pairs,
                                )
                                pbar.set_postfix_str(
                                    f"Loss: {total_loss / max(total_n, 1):.5f} ({batch_loss.item():.5f}); "
                                    + "Acc: {}; ".format(" ".join(map("{:.1f}".format, acc_values)))
                                    + f"Temperature: {temperature.item():.3f}"
                                )
                                pbar.update()
                finally:
                    if pbar is not None:
                        pbar.close()

                f.write(f"{epoch}\t{split}\t")
                if mode == "pairwise":
                    f.write(
                        ((len(ij) + 1) * "{:.5f}\t").format(
                            total_loss / max(total_n, 1),
                            *[
                                total_pairwise_loss[i, j] / max(total_pairs[i, j], 1)
                                for (i, j) in ij
                            ],
                        )
                    )
                    f.write(
                        (len(ij) * "{:.3f}\t").format(
                            *[
                                100 * total_correct[i, j] / max(total_pairs[i, j], 1)
                                for (i, j) in ij
                            ]
                        )
                    )
                else:
                    f.write(
                        ((num_targets * 2 + 1) * "{:.5f}\t").format(
                            total_loss / max(total_n, 1),
                            *[
                                total_pairwise_loss[i, j] / max(total_pairs[i, j], 1)
                                for i in range(num_targets)
                                for j in [0, 1]
                            ],
                        )
                    )
                    f.write(
                        ((num_targets * 2) * "{:.3f}\t").format(
                            *[
                                100 * total_correct[i, j] / max(total_pairs[i, j], 1)
                                for i in range(num_targets)
                                for j in [0, 1]
                            ]
                        )
                    )
                f.write("{:.5f}\n".format(temperature.item()))
                f.flush()

                split_loss = total_loss / max(total_n, 1)
                acc_values = accuracy_values(mode, num_targets, total_correct, total_pairs)
                logger.info(
                    f"Epoch: {epoch}; Split: {split}; Loss: {split_loss:.5f}; "
                    + "Acc: {}; ".format(" ".join(map("{:.1f}".format, acc_values)))
                    + f"Temperature: {temperature.item():.3f}"
                )

                if split == "valid":
                    last_split_loss = split_loss

            scheduler.step()
            loss = last_split_loss
            is_best = loss < best_loss
            if is_best:
                best_loss = loss

            save = {
                "epoch": epoch,
                "temperature": temperature.item(),
                "optim_dict": optim.state_dict(),
                "scheduler_dict": scheduler.state_dict(),
                "best_loss": best_loss,
                "loss": loss,
                "modality_types": modality_types,
            }
            for model_key, model in model_dict.items():
                save[f"{model_key}_state_dict"] = model.state_dict()

            if is_best:
                torch.save(save, os.path.join(output, ".best.pt"))
                shutil.move(os.path.join(output, ".best.pt"), os.path.join(output, "best.pt"))
            torch.save(save, os.path.join(output, ".checkpoint.pt"))
            shutil.move(os.path.join(output, ".checkpoint.pt"), checkpoint_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Pretrain SleepFM apnea encoders.")
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--dataset_file", type=str, default="dataset_events_-1.pickle")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_step_period", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--progress_unit", choices=["epoch", "batch"], default="epoch")
    parser.add_argument("--mode", choices=["pairwise", "leave_one_out"], default="pairwise")
    parser.add_argument(
        "--modality_types",
        type=parse_modality_types,
        default=parse_modality_types("respiratory,sleep_stages,ekg,eeg_stft"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(**vars(parse_args()))
