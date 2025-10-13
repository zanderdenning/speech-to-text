# Speech To Text

I have no idea what I'm doing

## How it works

It doesnt.

## How it should work

Most of it is magic PyTorch stuff that I don't fully understand. But the general pipeline is:
* Resample the audio to `SAMPLE_RATE`.
* Perform a bunch (`WAVELET_LEVELS`) of recursive wavelet transforms on it to extract features.
* Batch normalize the features.
* Throw them all into a 1D CNN, which outputs probabilities of each character.
* Use CTC as a loss function and to generate the prediction.

## Installation

Clone this repo, create and source a `venv`, and install the Python packages from `requirements.txt`.

## Running

`train.py` is the main script. It has the following command line arguments:

| Flag | Long Name | Purpose |
| --- | --- | --- |
| `-r` | `--retrain` | Retrain from scratch. |
| `-c` | `--checkpoint` | Load the existing model to resume training. |
| `-s` | `--save` | Save the model when training is done. |
| `-e <num_epochs>` | `--epochs` | Train for `num_epochs`. |
| `-S <frquency>` | `--save-frequency` | Save a checkpoint every `num_epochs` epochs. |
| `-t` | `--test` | Test the model. |
| `-v` | `--visualize` | Visualize the probabilities from the test result. Requires a GUI. |
| `-T <test_num>` | `--test-number` | Run test `test_num` instead of the first test. |
| `-C <num_tests>` | `--test-count` | Run `num_test` tests instead of the default 1. |

### Examples
Run 100 epochs to generate a fresh model: `./train.py -rs -e 100`
Run 500 more epochs on an existing model, saving every 20 epochs: `./train.py -cs -e 500 -S 20`
Run the model on test samples 3-6 and view the probabilities chart: `./train.py -tv -T 3 -C 4`