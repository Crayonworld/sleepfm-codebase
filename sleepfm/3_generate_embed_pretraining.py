import argparse
import os
import pickle
import sys
from pathlib import Path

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


def build_encoder(modality_type, device):
    model = models.EffNet(
        in_channel=MODALITY_IN_CHANNELS[modality_type],
        stride=2,
        dilation=1,
    )
    model.fc = torch.nn.Linear(model.fc.in_features, 512)
    if device.type == "cuda":
        model = torch.nn.DataParallel(model)
    return model.to(device)


def load_state_dict_flexible(model, state_dict):
    try:
        model.load_state_dict(state_dict)
        return
    except RuntimeError:
        pass

    model_is_parallel = isinstance(model, torch.nn.DataParallel)
    has_module_prefix = all(key.startswith("module.") for key in state_dict)
    if has_module_prefix and not model_is_parallel:
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    elif model_is_parallel and not has_module_prefix:
        state_dict = {f"module.{key}": value for key, value in state_dict.items()}
    model.load_state_dict(state_dict)


def generate_eval_embed(output_file, dataset_dir, dataset_file, batch_size, num_workers, splits):
    if dataset_dir is None:
        dataset_dir = PATH_TO_PROCESSED_DATA

    output_dir = os.path.join(dataset_dir, output_file)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = [item.strip() for item in splits.split(",") if item.strip()]

    checkpoint = torch.load(os.path.join(output_dir, "best.pt"), map_location=device)
    modality_types = checkpoint.get("modality_types", MODALITY_TYPES)
    logger.info(f"Generating embeddings for modalities: {modality_types}")

    dataset = {
        split: Dataset(
            os.path.join(dataset_dir, dataset_file),
            split=split,
            modality_type=modality_types,
        )
        for split in splits
    }

    model_dict = {
        modality_type: build_encoder(modality_type, device)
        for modality_type in modality_types
    }
    for modality_type, model in model_dict.items():
        load_state_dict_flexible(model, checkpoint[f"{modality_type}_state_dict"])
        model.eval()

    path_to_save = os.path.join(output_dir, "eval_data")
    os.makedirs(path_to_save, exist_ok=True)

    for split in splits:
        dataloader = torch.utils.data.DataLoader(
            dataset[split],
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            drop_last=False,
        )
        emb = [[] for _ in modality_types]
        with torch.no_grad():
            with tqdm.tqdm(total=len(dataloader), desc=("Embeddings for " + split)) as pbar:
                for batch in dataloader:
                    modality_batch = {
                        modality: tensor.to(device, dtype=torch.float)
                        for modality, tensor in zip(modality_types, batch)
                    }
                    for idx, modality in enumerate(modality_types):
                        emb[idx].append(
                            torch.nn.functional.normalize(
                                model_dict[modality](modality_batch[modality]),
                                dim=1,
                            ).detach().cpu()
                        )
                    pbar.update()

        emb = [torch.concat(items) for items in emb]
        dataset_prefix = dataset_file.rsplit(".", 1)[0]
        with open(os.path.join(path_to_save, f"{dataset_prefix}_{split}_emb.pickle"), "wb") as file:
            pickle.dump(emb, file)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate frozen SleepFM three-branch apnea embeddings.")
    parser.add_argument("output_file", help="Pretraining output directory under dataset_dir")
    parser.add_argument("--dataset_dir", type=str, default=None)
    parser.add_argument("--dataset_file", type=str, default="dataset_events_-1.pickle")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--splits", type=str, default="train,valid,test")
    return parser.parse_args()


if __name__ == "__main__":
    generate_eval_embed(**vars(parse_args()))
