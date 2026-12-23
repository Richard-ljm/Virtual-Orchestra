"""Train and deploy a frame-wise stereo gain controller on frozen estimates."""
import copy
import numpy as np
import torch
from torch import nn
from .dsp import BAND, EDGES, EPS, spectrum, waveform
from .data import write_csv, write_json

CONFIG = dict(seed=73, max_epochs=150, patience=20, learning_rate=.003, smoothness=.01)
BANDS = len(EDGES) + 1


def pool(values):
    """Sum channels and bins, retaining one row per STFT frame."""
    return np.stack([values[:, BAND == k].sum(axis=(0, 1)) for k in range(BANDS)], axis=1)


def powers(z):
    return pool(np.abs(z)**2)


def features(x_power, d_power):
    lx, ld = [np.log(v + EPS) for v in (x_power, d_power)]
    delta_x = np.diff(lx, axis=0, prepend=lx[:1])
    delta_d = np.diff(ld, axis=0, prepend=ld[:1])
    return np.concatenate([lx, ld, ld - lx, delta_x, delta_d], axis=1)


def training_pair(x, d, c):
    """Reduce the quadratic error to three sufficient statistics per band."""
    dx, dc = spectrum(d), spectrum(c)
    px, pd = powers(spectrum(x)), powers(dx)
    stats = np.stack([powers(dc), pool((dx.conj()*dc).real), pd], axis=-1)
    return features(px, pd), stats / (px.sum() + EPS)


class GainNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(30))
        self.register_buffer("scale", torch.ones(30))
        self.layers = nn.Sequential(
            nn.Linear(30, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, BANDS), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.layers((x - self.center) / self.scale)


def objective(gain, stats):
    target, cross, estimated = stats.unbind(dim=-1)
    error = target - 2 * gain * cross + gain.square() * estimated
    penalty = gain.diff(dim=1).square().mean()
    return error.sum(dim=(1, 2)).mean() + CONFIG["smoothness"] * penalty


def batch(pairs):
    return tuple(torch.from_numpy(np.stack(v)).float() for v in zip(*pairs))


def fit(fitting, validation, folder, provenance):
    """Fit on complete independent clips. Only validation selects the epoch."""
    torch.manual_seed(CONFIG["seed"])
    net = GainNet()
    x, stats = batch(fitting)
    vx, vstats = batch(validation)
    net.center.copy_(x.mean(dim=(0, 1)))
    net.scale.copy_(x.std(dim=(0, 1), unbiased=False).clamp_min(1e-5))
    optimizer = torch.optim.Adam(net.parameters(), lr=CONFIG["learning_rate"])
    best_loss, best_epoch = float("inf"), 0
    history = []
    for epoch in range(1, CONFIG["max_epochs"] + 1):
        net.train()
        optimizer.zero_grad()
        loss = objective(net(x), stats)
        loss.backward()
        optimizer.step()
        net.eval()
        with torch.no_grad():
            train = objective(net(x), stats).item()
            valid = objective(net(vx), vstats).item()
        if not np.isfinite([train, valid]).all():
            raise FloatingPointError("Non-finite training objective")
        history.append(dict(epoch=epoch, train=train, validation=valid))
        if valid < best_loss:
            best_loss, best_epoch = valid, epoch
            state = copy.deepcopy(net.state_dict())
        elif epoch - best_epoch >= CONFIG["patience"]:
            break
    write_csv(folder / "history.csv", history)
    torch.save(state, folder / "m3.pt")
    write_json(folder / "training.json", {
        **CONFIG, **provenance, "best_epoch": best_epoch, "epochs": len(history),
        "best_validation": best_loss, "n_fit": len(fitting), "n_validation": len(validation),
        "parameters": sum(p.numel() for p in net.parameters()), "architecture": [30, 32, 16, 6],
    })
    print(f"M3 selected epoch {best_epoch} of {len(history)}. Validation {best_loss:.6g}")
    return load_net(folder / "m3.pt")


def load_net(path):
    net = GainNet()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


@torch.inference_mode()
def predict(x, d, net):
    """Deploy with X and D only. Use the same curve in both channels."""
    dz = spectrum(d)
    inputs = features(powers(spectrum(x)), powers(dz))
    gains = net(torch.from_numpy(inputs).float()).numpy()
    removed = waveform(dz * gains[:, BAND].T[None, :, :], len(x))
    return x - removed, removed, gains
