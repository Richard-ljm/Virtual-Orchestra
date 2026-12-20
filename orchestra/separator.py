"""Inference-only reader for the published SynthSOD woodwinds X-UMX."""
import hashlib
import time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch import nn
from .data import RATE, digest

CHECKSUM = "c0df32c6a9ee50f066ef3f1c0edda3d040d4f328ff876759bd0ec4fd8f2ae828"
MODEL_ID = "SynthSOD-woodwinds/shared-stereo-mask-v1"
MODEL_RATE = 44100
WINDOW = 6 * MODEL_RATE
OVERLAP = MODEL_RATE
HEADROOM = 0.25


class Woodwinds:
    """Compute one shared mask and retain both complex stereo channels."""

    def __init__(self, checkpoint):
        if digest(checkpoint) != CHECKSUM:
            raise ValueError("Expected the SynthSOD woodwinds best_model.pth. Check its SHA-256.")
        # The published metadata includes one NumPy int64 and the Torch version.
        allowed = [(np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
                   np.dtype, np.dtypes.Int64DType, torch.torch_version.TorchVersion]
        with torch.serialization.safe_globals(allowed):
            package = torch.load(checkpoint, map_location="cpu", weights_only=True)
        cfg, self.weights = package["model_args"], package["state_dict"]
        self.window = self.weights["encoder.0.window"]
        self.bins = int(cfg["max_bin"])
        self.encoders, self.recurrent = {}, {}
        for name in cfg["sources"]:
            enc = nn.Sequential(nn.Linear(self.bins, 512, bias=False), nn.BatchNorm1d(512), nn.Tanh())
            self.encoders[name] = self._load(enc, f"layer_enc.{name}.enc.")
            rnn = nn.LSTM(512, 256, 3, bidirectional=True)
            self.recurrent[name] = self._load(rnn, f"layer_lstm.{name}.")
        decoder = nn.Sequential(nn.Linear(1024, 512, bias=False), nn.BatchNorm1d(512),
                                nn.ReLU(), nn.Linear(512, 2049, bias=False), nn.BatchNorm1d(2049))
        self.decoder = self._load(decoder, "layer_dec.Clarinet.dec.")

    def _load(self, module, prefix):
        module.load_state_dict({k.removeprefix(prefix): v for k, v in self.weights.items()
                                if k.startswith(prefix)})
        return module.eval()

    def mask(self, magnitude):
        w = self.weights
        x = magnitude[:, :self.bins]
        features = []
        for source, encoder in self.encoders.items():
            scaled = (x + w[f"mean_scale.input_mean_{source}"]) * w[f"mean_scale.input_scale_{source}"]
            features.append(encoder(scaled))
        shared = torch.stack(features).mean(0)
        # Averaging the skip branches commutes with concatenation.
        recurrent = torch.stack([layer(shared)[0] for layer in self.recurrent.values()]).mean(0)
        output = self.decoder(torch.cat([shared, recurrent], dim=1))
        return torch.relu(output * w["mean_scale.output_scale_Clarinet"]
                          + w["mean_scale.output_mean_Clarinet"])

    @torch.inference_mode()
    def _window(self, stereo):
        z = torch.stft(torch.from_numpy(stereo.T.copy()), 4096, 1024, window=self.window,
                       return_complex=True)
        mask = self.mask(z.abs().mean(0).T)
        y = torch.istft(z * mask.T, 4096, 1024, window=self.window, length=len(stereo))
        return y.T.numpy()

    def __call__(self, x, headroom=HEADROOM):
        # Centered polyphase resampling keeps frame zero at the same time.
        scaled = resample_poly(x * headroom, 147, 160, axis=0)
        length = len(scaled)
        if length < 4096:
            scaled = np.pad(scaled, ((0, 4096-length), (0, 0)))
        out = np.zeros_like(scaled)
        fade = np.sin(np.linspace(0, np.pi/2, OVERLAP, dtype="f"))[:, None]**2
        for start in range(0, len(scaled), WINDOW - OVERLAP):
            end = min(start + WINDOW, len(scaled))
            piece = self._window(scaled[start:end])
            if start:
                piece[:OVERLAP] *= fade
                out[start:start+OVERLAP] *= 1 - fade
            out[start:end] += piece
            if end == len(scaled):
                break
        restored = resample_poly(out[:length], 160, 147, axis=0)[:len(x)] / headroom
        if restored.shape != x.shape or not np.isfinite(restored).all():
            raise ValueError("Invalid model output.")
        return restored


def estimate(model, x, cache, label, headroom=HEADROOM):
    """Key the lossless cache by the actual input and inference protocol."""
    key = hashlib.sha256(x.tobytes())
    key.update(f"{CHECKSUM}/{MODEL_ID}/{WINDOW}/{OVERLAP}/{headroom}".encode())
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{label}-{key.hexdigest()[:20]}.wav"
    if path.exists():
        d, rate = sf.read(path, dtype="float32", always_2d=True)
        if rate == RATE and d.shape == x.shape and np.isfinite(d).all():
            return d, None
    begin = time.perf_counter()
    d = model(x, headroom)
    elapsed = time.perf_counter() - begin
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, d, RATE, subtype="FLOAT")
    tmp.replace(path)
    return d, elapsed
