from random import random
import soundfile as sf
import librosa
import torch
from torch.utils import data
import numpy as np
import random
from scipy import signal

# ==============================================================================
# Original pre-mixed dataset (for use with pre-generated synthetic data)
# ==============================================================================
NOISY_DATABASE_TRAIN = '/home/nick/PycharmProjects/SEtrain/synthetic_data/train_noisy'
NOISY_DATABASE_VALID = '/home/nick/PycharmProjects/SEtrain/synthetic_data/dev_noisy'


class DNS3Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        fs=16000,
        length_in_seconds=8,
        num_data_tot=720000,
        num_data_per_epoch=40000,
        random_start_point=False,
        train=True
    ):
        if train:
            print("You are using this DNS3 training data:", NOISY_DATABASE_TRAIN)
        else:
            print("You are using this DNS3 validation data:", NOISY_DATABASE_VALID)
        self.noisy_database_train = sorted(librosa.util.find_files(NOISY_DATABASE_TRAIN, ext='wav'))[:num_data_tot]
        self.noisy_database_valid = sorted(librosa.util.find_files(NOISY_DATABASE_VALID, ext='wav'))
        self.L = int(length_in_seconds * fs)
        self.random_start_point = random_start_point
        self.fs = fs
        self.length_in_seconds = length_in_seconds
        self.num_data_per_epoch = num_data_per_epoch
        self.train = train

    def sample_data_per_epoch(self):
        self.noisy_data_train = random.choices(self.noisy_database_train, k=self.num_data_per_epoch)

    def __getitem__(self, idx):
        if self.train:
            noisy_list = self.noisy_data_train
        else:
            noisy_list = self.noisy_database_valid

        if self.random_start_point:
            Begin_S = int(np.random.uniform(0, 10 - self.length_in_seconds)) * self.fs
            noisy, _ = sf.read(noisy_list[idx], dtype='float32',start= Begin_S,stop = Begin_S + self.L)
            clean, _ = sf.read(noisy_list[idx].replace('noisy', 'clean'), dtype='float32',start=Begin_S, stop=Begin_S + self.L)

        else:
            noisy, _ = sf.read(noisy_list[idx], dtype='float32',start= 0, stop = self.L)
            clean, _ = sf.read(noisy_list[idx].replace('noisy', 'clean'), dtype='float32', start=0, stop=self.L)

        return noisy, clean

    def __len__(self):
        if self.train:
            return self.num_data_per_epoch
        else:
            return len(self.noisy_database_valid)


# ==============================================================================
# On-the-fly mixing dataset (uses raw DNS3: clean, noise, RIR)
# ==============================================================================

def _convolve_rir(speech, rir):
    """Apply room impulse response to speech via FFT convolution."""
    reverberant = signal.fftconvolve(speech, rir, mode="full")
    return reverberant[:speech.shape[0]]


def _make_mixture(rev_clean, noise, drb_clean, snr, eps=1e-8):
    """
    Mix reverberant clean speech with noise at a given SNR.
    Returns (mixture, dereverberant_clean_target).
    """
    amp = 0.5 * np.random.rand() + 0.01
    drb_clean = amp * drb_clean / (np.max(np.abs(rev_clean)) + eps)
    rev_clean = amp * rev_clean / (np.max(np.abs(rev_clean)) + eps)

    norm_noise = noise * np.sqrt(np.sum(rev_clean ** 2) + eps) / np.sqrt(np.sum(noise ** 2) + eps)
    alpha = 10 ** (-snr * 1.5 / 20)

    mixture = rev_clean + alpha * norm_noise

    M = max(np.max(np.abs(mixture)), np.max(np.abs(rev_clean)), np.max(np.abs(alpha * norm_noise))) + eps
    if M > 1.0:
        mixture = mixture / M
        rev_clean = rev_clean / M
        drb_clean = drb_clean / M

    return mixture, drb_clean


class DNS3OnTheFlyDataset(torch.utils.data.Dataset):
    """
    On-the-fly mixing dataset for DNS3 challenge data.
    Reads raw clean speech, noise, and RIR files and synthesises
    noisy/clean pairs dynamically during training.

    Config keys (YAML):
        clean_dir    : path to clean speech root (with subdirs)
        noise_dir    : path to noise root
        rir_dir      : path to impulse responses root
        fs           : sample rate (default 16000)
        length_in_seconds : segment length (default 10)
        snr_range    : [min, max] SNR in dB (default [-5, 15])
        num_data_per_epoch : how many samples per epoch (default 40000)
        train        : True for training, False for validation
        val_num      : number of validation samples (default 1000)
    """

    def __init__(
        self,
        clean_dir='',
        noise_dir='',
        rir_dir='',
        fs=16000,
        length_in_seconds=10,
        snr_range=None,
        num_data_per_epoch=40000,
        train=True,
        val_num=1000,
    ):
        if snr_range is None:
            snr_range = [-5, 15]

        self.fs = fs
        self.L = int(length_in_seconds * fs)
        self.length_in_seconds = length_in_seconds
        self.snr_range = snr_range
        self.num_data_per_epoch = num_data_per_epoch
        self.train = train
        self.val_num = val_num

        # Discover all wav files
        print(f"[DNS3OnTheFly] Scanning {clean_dir} for clean speech ...")
        self.all_clean = sorted(librosa.util.find_files(clean_dir, ext='wav'))
        print(f"[DNS3OnTheFly]   found {len(self.all_clean)} clean files")

        print(f"[DNS3OnTheFly] Scanning {noise_dir} for noise ...")
        self.all_noise = sorted(librosa.util.find_files(noise_dir, ext='wav'))
        print(f"[DNS3OnTheFly]   found {len(self.all_noise)} noise files")

        print(f"[DNS3OnTheFly] Scanning {rir_dir} for RIR ...")
        self.all_rir = sorted(librosa.util.find_files(rir_dir, ext='wav'))
        print(f"[DNS3OnTheFly]   found {len(self.all_rir)} RIR files")

        assert len(self.all_clean) > 0, f"No clean wav files found in {clean_dir}"
        assert len(self.all_noise) > 0, f"No noise wav files found in {noise_dir}"
        assert len(self.all_rir) > 0, f"No RIR wav files found in {rir_dir}"

        # Split clean files into train / val (90 / 10)
        split = int(len(self.all_clean) * 0.9)
        if train:
            self.clean_files = self.all_clean[:split]
        else:
            self.clean_files = self.all_clean[split:]

        # Pre-generate fixed indices for validation (deterministic across epochs)
        if not train:
            rng = np.random.RandomState(42)
            self._val_clean_idx = rng.choice(len(self.clean_files), val_num, replace=True)
            self._val_noise_idx = rng.choice(len(self.all_noise), val_num, replace=True)
            self._val_rir_idx = rng.choice(len(self.all_rir), val_num, replace=True)
            self._val_start_clean = rng.uniform(0, 1, val_num)
            self._val_start_noise = rng.uniform(0, 1, val_num)
            self._val_snr = rng.uniform(snr_range[0], snr_range[1], val_num)

        print(f"[DNS3OnTheFly] mode={'train' if train else 'val'}, "
              f"clean={len(self.clean_files)}, "
              f"noise={len(self.all_noise)}, rir={len(self.all_rir)}, "
              f"samples_per_epoch={self.num_data_per_epoch if train else val_num}")

    # ----- helpers -----

    def _crop_or_pad(self, wav, start_frac=0.0):
        """Crop a wav to self.L samples starting from a fractional offset, or pad if short."""
        L = self.L
        if len(wav) <= L:
            # pad with zeros on the right
            out = np.zeros(L, dtype=wav.dtype)
            out[:len(wav)] = wav
            return out
        max_start = len(wav) - L
        start = int(start_frac * max_start)
        return wav[start:start + L]

    def _load_rir(self, rir_path):
        """Load RIR, handle multi-channel (take first ch), trim to direct-path onward."""
        rir, _ = sf.read(rir_path, dtype='float32')
        if len(rir.shape) > 1:
            rir = rir[:, 0]
        # align to direct arrival
        max_index = np.argmax(np.abs(rir))
        rir = rir[max_index:]
        # early RIR: first 100 ms (dereverberant target)
        early_len = min(int(0.1 * self.fs), len(rir))
        rir_early = rir[:early_len]
        return rir, rir_early

    # ----- public -----

    def sample_data_per_epoch(self):
        """Called at the start of each training epoch — no-op for on-the-fly."""
        pass  # mixing is random each call; kept for compatibility with train.py

    def __getitem__(self, idx):
        if self.train:
            clean_path = random.choice(self.clean_files)
            noise_path = random.choice(self.all_noise)
            rir_path = random.choice(self.all_rir)
            snr = random.uniform(self.snr_range[0], self.snr_range[1])
        else:
            clean_path = self.clean_files[self._val_clean_idx[idx]]
            noise_path = self.all_noise[self._val_noise_idx[idx]]
            rir_path = self.all_rir[self._val_rir_idx[idx]]
            snr = self._val_snr[idx]

        # load and crop/pad
        clean_wav, sr = sf.read(clean_path, dtype='float32')
        noise_wav, _ = sf.read(noise_path, dtype='float32')

        clean_wav = self._crop_or_pad(clean_wav, random.random() if self.train else self._val_start_clean[idx])
        noise_wav = self._crop_or_pad(noise_wav, random.random() if self.train else self._val_start_noise[idx])

        # apply RIR
        rir, rir_early = self._load_rir(rir_path)
        rev_clean = _convolve_rir(clean_wav, rir)
        drb_clean = _convolve_rir(clean_wav, rir_early)

        # pad noise / rev_clean to same length
        L = self.L
        if len(rev_clean) < L:
            rev_clean = np.pad(rev_clean, (0, L - len(rev_clean)))
        else:
            rev_clean = rev_clean[:L]

        if len(drb_clean) < L:
            drb_clean = np.pad(drb_clean, (0, L - len(drb_clean)))
        else:
            drb_clean = drb_clean[:L]

        if len(noise_wav) < L:
            noise_wav = np.pad(noise_wav, (0, L - len(noise_wav)))
        else:
            noise_wav = noise_wav[:L]

        # mix
        mixture, target = _make_mixture(rev_clean, noise_wav, drb_clean, snr)

        return mixture.astype(np.float32), target.astype(np.float32)

    def __len__(self):
        if self.train:
            return self.num_data_per_epoch
        else:
            return self.val_num


if __name__ == '__main__':
    from tqdm import tqdm
    from omegaconf import OmegaConf

    config = OmegaConf.load('configs/cfg_train.yaml')

    train_dataset = DNS3OnTheFlyDataset(**config['train_dataset'])
    train_dataloader = data.DataLoader(train_dataset, **config['train_dataloader'])

    validation_dataset = DNS3OnTheFlyDataset(**config['validation_dataset'])
    validation_dataloader = data.DataLoader(validation_dataset, **config['validation_dataloader'])

    print(len(train_dataloader), len(validation_dataloader))

    for noisy, clean in tqdm(train_dataloader):
        print(noisy.shape, clean.shape)
        break

    for noisy, clean in tqdm(validation_dataloader):
        print(noisy.shape, clean.shape)
        break
