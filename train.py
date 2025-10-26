#!/usr/bin/env python3

import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from torch import Tensor
from torch.utils.data import Dataset
import math
from rich.progress import track
import argparse
import matplotlib.pyplot as plt
import numpy as np
import os
import warnings
from functools import lru_cache

from tokens import *

warnings.filterwarnings("ignore", message=".*")

SAMPLE_RATE = 16000
TRAINING_SAMPLES = 1024 # Size of per-epoch random subset (must be a multiple of BATCH_SIZE)
WAVELET_LEVELS = 4 # 4
FEATURES = 2 ** WAVELET_LEVELS # 201
LAYER_1_OUT = 64 # 256
LAYER_2_OUT = 64 # 256
LAYER_3_OUT = 64 # 256
LAYER_4_OUT = 64 # 256
KERNEL_SIZE = 9 # 9 # 5
PADDING = KERNEL_SIZE // 2
STRIDE = 2
TRAINING_MAX_SAMPLES = 10000000
TESTING_MAX_SAMPLES = 10000000
MAX_SAMPLE_CHARS = 20
TEMPERATURE = 1.0
BATCH_SIZE = 128 # 8
IN_MEMORY_CACHE_SIZE = 2048
SAMPLE_RATIO = FEATURES * 16

SQRT2 = math.sqrt(2)
SQRT3 = math.sqrt(3)
FOUR_SQRT2 = 4.0 * SQRT2

WAVELET_H = [(1 + SQRT3) * FOUR_SQRT2, (3 + SQRT3) * FOUR_SQRT2, (3 - SQRT3) * FOUR_SQRT2, (1 - SQRT3) * FOUR_SQRT2]
WAVELET_G = [WAVELET_H[3], -WAVELET_H[2], WAVELET_H[1], -WAVELET_H[0]]

# def filtered_samples(filter: Callable[[tuple[str, int, str, int, int, int]], bool], max_samples: int, source: torchaudio.datasets.LIBRISPEECH) -> Generator[tuple[Tensor, int, str, int, int, int]]:
#     found = 0
#     for i in range(max_samples):
#         metadata = source.get_metadata(i)
#         if filter(metadata):
#             yield source[i]
#             found += 1
#             if found == max_samples:
#                 return

# def filter_chars(sample: tuple[str, int, str, int, int, int]) -> bool:
#     return len(sample[2]) <= MAX_SAMPLE_CHARS

if not os.path.exists("data"):
    os.makedirs("data")

class CachedDataset(Dataset):

    dataset: Dataset
    cache: str

    def __init__(self, dataset: Dataset, cache: str):
        self.dataset = dataset
        self.cache = cache
        if not os.path.exists(cache):
            os.makedirs(cache)
    
    @lru_cache(maxsize=IN_MEMORY_CACHE_SIZE)
    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        file = os.path.join(self.cache, f"{idx}.pth")
        if os.path.exists(file):
            try:
                data = torch.load(file)
                return data[0], data[1]
            except Exception as e:
                print(file)
                raise e
        waveform, sr, transcript, *_ = self.dataset[idx]
        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
        waveform = waveform.mean(dim=0)
        extracted = extract_features(np.asarray(waveform.tolist(), dtype=np.float32))
        features = torch.tensor(extracted, dtype=torch.float32).transpose(0, 1)
        targets = torch.tensor(text_to_ids(transcript.lower()), dtype=torch.long)
        torch.save([features, targets], file)
        return features, targets
    
    def __len__(self):
        return len(self.dataset)
    
    def collate(self, batch):
        features, targets = zip(*batch)
        features = torch.nn.utils.rnn.pad_sequence(features, batch_first=True).transpose(1, 2)
        targets = torch.nn.utils.rnn.pad_sequence(targets, batch_first=True)       
        return features, targets

    def get_raw(self, idx: int) -> Tensor:
        waveform, sr, *_ = self.dataset[idx]
        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
        return waveform.mean(dim=0)
 

# dataset_train = list(filtered_samples(filter_chars, TRAINING_SAMPLES, torchaudio.datasets.CMUARCTIC("./data", download=True)))
# dataset_train = list(filtered_samples(filter_chars, TRAINING_SAMPLES, torchaudio.datasets.LIBRISPEECH("./data", url="train-clean-100", download=True)))
# dataset_test = list(filtered_samples(filter_chars, TEST_SAMPLES, torchaudio.datasets.LIBRISPEECH("./data", url="test-clean", download=True)))
# dataset_test = torchaudio.datasets.LIBRISPEECH("./data", url="test-clean", download=True)

# dataset_train = load_dataset("mozilla-foundation/common_voice_17_0", "en", split="train", streaming=True, trust_remote_code=True)
# print([s["sentence"] for s in dataset_train.take(1)])
# print(dataset_train.info)
# print(next(iter(dataset_train.shuffle()(1000000)))["sentence"])
# dataset_train_meta = load_dataset_builder("mozilla-foundation/common_voice_17_0", "en")
# print(dir(dataset_train_meta))
# print(dataset_train_meta)

# exit()

dataset_train = CachedDataset(torchaudio.datasets.SPEECHCOMMANDS("./data", subset="training", download=True), "cache/sc/train")
dataset_test = CachedDataset(torchaudio.datasets.SPEECHCOMMANDS("./data", subset="testing", download=True), "cache/sc/test")

dataset_train_size = len(dataset_train)
dataset_test_size = len(dataset_test)

def wavelet(vec: np.ndarray[np.float32], levels) -> np.ndarray[np.float32]:
    n = len(vec)
    half = n // 2
    approx = np.zeros(half, dtype=np.float32)
    detail = np.zeros(half, dtype=np.float32)
    vec = np.concatenate((vec, np.zeros(3)))
    for k in range(4):
        rolled = np.roll(vec, -k)[::2]
        approx += WAVELET_H[k] * rolled[:half]
        detail += WAVELET_G[k] * rolled[:half]
    if levels == 1:
        return np.vstack((approx, detail))
    return np.vstack((wavelet(approx, levels - 1), wavelet(detail, levels - 1)))

def extract_features(waveform: np.ndarray[np.float32]) -> np.ndarray[np.float32]:
    features = wavelet(waveform, WAVELET_LEVELS)
    means = features.mean(0, keepdims=True)
    stds = features.std(0, keepdims=True) + 1e-6
    features = (features - means) / stds
    global_mean = features.mean()
    global_std = features.std() + 1e-6
    return (features - global_mean) / global_std

class STT1DCNN(nn.Module):
    
    def __init__(self):
        super().__init__()
        conv1 = nn.Conv1d(in_channels=FEATURES, out_channels=LAYER_1_OUT, kernel_size=KERNEL_SIZE, stride=STRIDE, padding=PADDING)
        conv2 = nn.Conv1d(in_channels=LAYER_2_OUT, out_channels=LAYER_3_OUT, kernel_size=KERNEL_SIZE, stride=STRIDE * 2, padding=PADDING)
        conv3 = nn.Conv1d(in_channels=LAYER_2_OUT, out_channels=LAYER_3_OUT, kernel_size=KERNEL_SIZE, stride=STRIDE, padding=PADDING, dilation=2)
        conv_final = nn.Conv1d(in_channels=LAYER_4_OUT, out_channels=CHARACTERS, kernel_size=1, stride=1, padding=0)
        self.net = nn.Sequential(
            conv1,
            nn.BatchNorm1d(LAYER_1_OUT),
            nn.ReLU(),
            # nn.Conv1d(in_channels=LAYER_1_OUT, out_channels=LAYER_2_OUT, kernel_size=KERNEL_SIZE, stride=1, padding=2),
            # nn.ReLU(),
            conv2,
            nn.BatchNorm1d(LAYER_3_OUT),
            nn.ReLU(),
            conv3,
            nn.BatchNorm1d(LAYER_3_OUT),
            nn.ReLU(),
            conv_final
        )
        self.gru = nn.GRU(LAYER_3_OUT, LAYER_3_OUT, num_layers=1, bidirectional=True, batch_first=True)
        self.classifier = nn.Linear(LAYER_3_OUT * 2, CHARACTERS)
        with torch.no_grad():
            conv1.weight.data *= 0.1
            conv2.weight.data *= 0.1
            conv_final.bias[BLANK] -= 1.0
    
    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)
        # convolved = self.net(x)
        # grued, _ = self.gru(convolved.transpose(1, 2))
        # classified = self.classifier(grued)
        # return classified.transpose(1, 2)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = STT1DCNN().to(device)
ctc_loss_fn = nn.CTCLoss(blank=BLANK, zero_infinity=True).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
# scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", factor=0.5, patience=3)

def decode(logits: Tensor) -> str:
    preds = logits.argmax(dim=1).cpu().tolist()
    print(preds)
    out = []
    prev = None
    for p in preds:
        if p != prev and p != BLANK:
            out.append(p)
        prev = p
    return ids_to_text(out)

def visualize(logits: Tensor, waveform: Tensor, expected: str, result: str) -> None:
    raw_probs = logits.exp()
    probs = raw_probs.detach().cpu().numpy().T
    display_waveform = waveform.cpu().numpy()
    prob_time = np.arange(probs.shape[1]) * SAMPLE_RATIO / SAMPLE_RATE
    waveform_time = np.arange(len(waveform)) / SAMPLE_RATE
    fig, (plot_wf, plot_prob) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [1, 2]})

    plot_wf.plot(waveform_time, display_waveform, color="black", linewidth=0.5)
    plot_wf.set_ylabel("Amplitude")
    plot_wf.set_title(f"Target: {expected}\nResult: {result}")

    heatmap = plot_prob.imshow(probs, aspect="auto", origin="lower", cmap="viridis", extent=[prob_time[0], prob_time[-1], 0, probs.shape[0]])
    plot_prob.set_yticks(np.arange(CHARACTERS), CHAR_LIST)
    plot_prob.set_xlabel("Time")
    plot_prob.set_ylabel("Character")

    # fig.colorbar(heatmap, ax=plot_prob, label="Probability") # Nice to have but breaks horizontal plot alignment
    plt.show()

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain", "-r", action=argparse.BooleanOptionalAction)
    parser.add_argument("--save", "-s", action=argparse.BooleanOptionalAction)
    parser.add_argument("--test", "-t", action=argparse.BooleanOptionalAction)
    parser.add_argument("--visualize", "-v", action=argparse.BooleanOptionalAction)
    parser.add_argument("--checkpoint", "-c", action=argparse.BooleanOptionalAction)
    parser.add_argument("--epochs", "-e", type=int, default=0)
    parser.add_argument("--save-frequency", "-S", type=int, default=-1)
    parser.add_argument("--test-number", "-T", type=int, default=np.random.randint(0, dataset_test_size))
    parser.add_argument("--test-count", "-C", type=int, default=1)
    args = parser.parse_args()

    do_training = args.retrain or args.checkpoint or args.save
    do_load = (not args.retrain) or args.checkpoint

    if do_load:
        state = torch.load("model.pth", map_location=device)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer_state"])
        # scheduler.load_state_dict(state["scheduler_state"])

    if do_training:
        for epoch in track(range(args.epochs), "Training..."):
            total_loss = 0
            dataloader_train = torch.utils.data.DataLoader(
                dataset_train,
                batch_size=BATCH_SIZE,
                num_workers=4,
                collate_fn=dataset_train.collate,
                sampler=torch.utils.data.SubsetRandomSampler(np.random.choice(dataset_train_size, TRAINING_SAMPLES, replace=False))
            )
            for features, targets in dataloader_train:
                features = features.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                logits = model(features)
                logits /= TEMPERATURE
                log_probs = logits.log_softmax(dim=1)
                log_probs = log_probs.permute(2, 0, 1)

                input_lengths = torch.tensor([logits.size(2)] * features.size(0), dtype=torch.long, device=device)
                target_lengths = (targets != 0).sum(dim=1)

                optimizer.zero_grad()
                loss = ctc_loss_fn(log_probs, targets, input_lengths, target_lengths)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            # scheduler.step(total_loss)
            print(f"Epoch {epoch} loss: {total_loss}")
            if args.save and args.save_frequency != -1 and (epoch + 1) % args.save_frequency == 0:
                torch.save({
                    "state_dict": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    # "scheduler_state": scheduler.state_dict()
                }, "model.pth")
        
    if args.save:
        torch.save({
            "state_dict": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            # "scheduler_state": scheduler.state_dict()
        }, "model.pth")

    if args.test:
        model.eval()
        test_indices = np.random.RandomState(seed=0).permutation(dataset_test_size)
        for i in range(args.test_count):
            i = test_indices[(i + args.test_number) % dataset_test_size]
            features, targets, *_ = dataset_test[i]
            features = features.to(device).unsqueeze(0).transpose(1, 2)
            logits = model(features)
            logits /= TEMPERATURE
            logits = logits.log_softmax(1).squeeze(0).transpose(0, 1)
            result = decode(logits)
            transcript = ids_to_text(targets.tolist())
            if args.visualize:
                waveform = dataset_test.get_raw(i)
                visualize(logits, waveform, transcript.lower(), result)
            print(f"Target: {transcript.lower()}")
            print(f"Result: {result}")