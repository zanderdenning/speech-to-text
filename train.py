#!/usr/bin/env python3

import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from torch import Tensor
import math
from rich.progress import track, Progress
import argparse
import matplotlib.pyplot as plt
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Generator, Callable

from tokens import *

SAMPLE_RATE = 16000
TRAINING_SAMPLES = 1000
WAVELET_LEVELS = 4 # 4
FEATURES = 2 ** WAVELET_LEVELS # 201
LAYER_1_OUT = 64 # 256
LAYER_2_OUT = 64 # 256
LAYER_3_OUT = 64 # 256
LAYER_4_OUT = 64 # 256
KERNEL_SIZE = 9 # 9 # 5
PADDING = KERNEL_SIZE // 2
STRIDE = 4
TEST_SAMPLES = 1
TRAINING_MAX_SAMPLES = 10000000
TESTING_MAX_SAMPLES = 10000000
MAX_SAMPLE_CHARS = 20
TEMPERATURE = 1.0

SQRT2 = math.sqrt(2)
SQRT3 = math.sqrt(3)
FOUR_SQRT2 = 4.0 * SQRT2

WAVELET_H = [(1 + SQRT3) * FOUR_SQRT2, (3 + SQRT3) * FOUR_SQRT2, (3 - SQRT3) * FOUR_SQRT2, (1 - SQRT3) * FOUR_SQRT2]
WAVELET_G = [WAVELET_H[3], -WAVELET_H[2], WAVELET_H[1], -WAVELET_H[0]]

def filtered_samples(filter: Callable[[tuple[str, int, str, int, int, int]], bool], max_samples: int, source: torchaudio.datasets.LIBRISPEECH) -> Generator[tuple[Tensor, int, str, int, int, int]]:
    found = 0
    for i in range(max_samples):
        metadata = source.get_metadata(i)
        if filter(metadata):
            yield source[i]
            found += 1
            if found == max_samples:
                return

def filter_chars(sample: tuple[str, int, str, int, int, int]) -> bool:
    return len(sample[2]) <= MAX_SAMPLE_CHARS

# dataset_train = list(filtered_samples(filter_chars, TRAINING_SAMPLES, torchaudio.datasets.CMUARCTIC("./data", download=True)))
dataset_train = torchaudio.datasets.SPEECHCOMMANDS("./data", download=True)
# dataset_train = list(filtered_samples(filter_chars, TRAINING_SAMPLES, torchaudio.datasets.LIBRISPEECH("./data", url="train-clean-100", download=True)))
# print(len(dataset_train))
# dataset_test = list(filtered_samples(filter_chars, TEST_SAMPLES, torchaudio.datasets.LIBRISPEECH("./data", url="test-clean", download=True)))
# dataset_test = torchaudio.datasets.LIBRISPEECH("./data", url="test-clean", download=True)
dataset_test = torchaudio.datasets.SPEECHCOMMANDS("./data", download=True)
# print(len(dataset_test))

features_cache = {}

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
        conv2 = nn.Conv1d(in_channels=LAYER_2_OUT, out_channels=LAYER_3_OUT, kernel_size=KERNEL_SIZE, stride=STRIDE, padding=PADDING)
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
            # nn.Conv1d(in_channels=LAYER_3_OUT, out_channels=LAYER_4_OUT, kernel_size=KERNEL_SIZE, stride=1, padding=2),
            # nn.ReLU(),
            conv_final
        )
        with torch.no_grad():
            conv1.weight.data *= 0.1
            conv2.weight.data *= 0.1
            conv_final.bias[BLANK] -= 1.0
    
    def forward(self, x: Tensor) -> Tensor:
        x = x.transpose(0, 1).unsqueeze(0)
        logits = self.net(x)
        return logits.squeeze(0).transpose(0, 1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = STT1DCNN().to(device)
ctc_loss_fn = nn.CTCLoss(blank=BLANK, zero_infinity=True)
optimizer = optim.Adam(model.parameters(), lr=1e-5)

def train_step(features: Tensor, transcript: str) -> float:
    logits = model(features)
    logits /= TEMPERATURE
    log_probs = logits.log_softmax(1)

    targets = torch.tensor(text_to_ids(transcript), dtype=torch.long).to(device)
    input_lengths = torch.tensor([logits.size(0)], dtype=torch.long)
    target_lengths = torch.tensor([len(targets)], dtype=torch.long)

    loss = ctc_loss_fn(log_probs.unsqueeze(1), targets.unsqueeze(0), input_lengths, target_lengths)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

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

def visualize(logits: Tensor, expected: str, result: str) -> None:
    raw_probs = logits.exp()
    probs = raw_probs.detach().cpu().numpy().T
    plt.figure(figsize=(12, 6))
    plt.imshow(probs[:,:], aspect="auto", origin="lower", cmap="viridis")
    print(CHAR_LIST)
    plt.yticks(np.arange(CHARACTERS), CHAR_LIST)
    plt.xlabel("Time")
    plt.ylabel("Char")
    plt.colorbar(label="Prob")
    plt.title(f"Target: {expected}\nResult: {result}")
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
    parser.add_argument("--test-number", "-T", type=int, default=0)
    args = parser.parse_args()

    do_training = args.retrain or args.checkpoint or args.save
    do_load = (not args.retrain) or args.checkpoint

    if do_load:
        state = torch.load("model.pth", map_location=device)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer_state"])

    if do_training:
        data_sum = np.zeros(2 ** WAVELET_LEVELS)
        data_sum_squares = np.zeros(2 ** WAVELET_LEVELS)
        for i in track(range(TRAINING_SAMPLES), "Extracting features..."):
            waveform, sr, *_ = dataset_train[i]
            if sr != SAMPLE_RATE:
                waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
            waveform = waveform.mean(dim=0)
            extracted = extract_features(np.asarray(waveform.tolist(), dtype=np.float32))
            features_cache[i] = torch.tensor(extracted, dtype=torch.float32).transpose(0, 1)

        for epoch in track(range(args.epochs), "Training..."):
            total_loss = 0
            for i in range(TRAINING_SAMPLES):
                waveform, sr, transcript, *_ = dataset_train[i]
                loss = train_step(features_cache[i], transcript.lower())
                total_loss += loss
            print(f"Epoch {epoch} loss: {total_loss}")
            if args.save and args.save_frequency != -1 and (epoch + 1) % args.save_frequency == 0:
                torch.save({"state_dict": model.state_dict(), "optimizer_state": optimizer.state_dict()}, "model.pth")
            
        for name, p in model.named_parameters():
            if p.grad is None:
                print(name, "grad=None")
            else:
                print(name, p.data.norm().item())
        print("final bias", model.net[-1].bias.data[:8])
        
    if args.save:
        torch.save({"state_dict": model.state_dict(), "optimizer_state": optimizer.state_dict()}, "model.pth")

    if args.test:
        model.eval()
        for i in range(TEST_SAMPLES):
            waveform, sr, transcript, *_ = dataset_test[i + args.test_number]
            if sr != SAMPLE_RATE:
                waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
            waveform = waveform.mean(dim=0)
            features_np = extract_features(np.asarray(waveform.tolist(), dtype=np.float32))
            features = torch.tensor(features_np, dtype=torch.float32).transpose(0, 1).to(device)
            logits = model(features)
            logits /= TEMPERATURE
            logits = logits.log_softmax(1)
            result = decode(logits)
            if args.visualize:
                visualize(logits, transcript.lower(), result)
            print(f"Target: {transcript.lower()}")
            print(f"Result: {result}")