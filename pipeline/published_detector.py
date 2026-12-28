"""Step 9: run the published detector (MVT-Flow, Brockmann et al. 2024) and ask it for the faulty joint.

    git clone https://github.com/vorausrobotik/voraus-ad-dataset published_detector      (into this folder)
    pip install "FrEIA @ git+https://github.com/VLL-HD/FrEIA@14484f1f875d5c4fedb9c4ff9d7eaa3f276bf150" pydantic
    python published_detector.py <seed>        with seeds 177 (the authors'), 178 and 179

The authors' model, data loader and settings are used as they are; only the training loop is repeated here, so that it can
run on a Mac's graphics chip. The score is that of the last epoch, as in the paper: no epoch is chosen with test data.
The detector gives one score per cycle, not a joint. For the joint we look inside: it turns every signal into noise and
only its order is shuffled, so each output still belongs to one signal. The joint named is the one with the signal whose
output grew most compared with normal training cycles, which is the largest-error rule applied to this detector.
"""
import random
import re
import sys
import time
import numpy as np
import torch
from data import FILE, HERE, RESULTS

SOURCE = HERE / "published_detector"


def run(seed):
    sys.path.insert(0, str(SOURCE))
    from configuration import Configuration
    from normalizing_flow import NormalizingFlow, get_loss, get_loss_per_sample
    from voraus_ad import Signals, load_torch_dataloaders
    c = Configuration(columns="machine", epochs=70, frequencyDivider=1, trainGain=1.0, seed=seed, batchsize=32, nCouplingBlocks=4, clamp=1.2, learningRate=8e-4,
                      normalize=True, pad=True, nHiddenLayers=0, scale=2, kernelSize1=13, dilation1=2, kernelSize2=1, dilation2=1, kernelSize3=1, dilation3=1,
                      milestones=[11, 61], gamma=0.1)                                                   # the settings in the authors' train.py
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    columns = list(Signals.groups()["machine"])
    train, test, loader, _ = load_torch_dataloaders(dataset=FILE, batch_size=32, columns=tuple(columns), seed=seed, frequency_divider=1, train_gain=1.0, normalize=True, pad=True)
    steps, signals = train.tensors[0].shape
    model = NormalizingFlow((signals, steps), c).float().to(device); optimizer = torch.optim.Adam(model.parameters(), lr=c.learning_rate)
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=c.milestones, gamma=c.gamma); began = time.time()
    for epoch in range(c.epochs):
        model.train(); total = 0
        for x, _ in loader:
            optimizer.zero_grad(); z, jacobian = model(x.float().to(device).transpose(2, 1))
            loss = get_loss(z, jacobian.sum(dim=tuple(range(1, jacobian.dim())))); loss.backward(); optimizer.step(); total += loss.item()
        schedule.step()
        if epoch % 5 == 0 or epoch == c.epochs - 1: print(seed, "epoch", epoch, "loss", round(total / len(loader), 4), f"{time.time() - began:.0f} s", flush=True)
    order = np.arange(signals)                                                       # which signal ends up at which output
    for node in model.node_list:
        if hasattr(node.module, "perm"): order = order[node.module.perm.cpu().numpy()]
    model.eval(); score, energy = [], []
    with torch.no_grad():
        for data in (train, test):
            for i in range(0, len(data), 32):
                x = torch.stack(data.tensors[i:i + 32]).float().to(device); z, jacobian = model(x.transpose(2, 1))
                score.append(get_loss_per_sample(z, jacobian.sum(dim=tuple(range(1, jacobian.dim())))).cpu().numpy())
                e = np.empty((len(x), signals), "float32"); e[:, order] = (z ** 2).mean(2).cpu().numpy(); energy.append(e)
    label = train.labels + test.labels
    np.savez_compressed(RESULTS / f"published_seed{seed}.npz", columns=np.array(columns), score=np.concatenate(score), energy=np.concatenate(energy),
                        training=np.arange(len(label)) < len(train), category=[v["category"] for v in label], variant=[v["variant"] for v in label])


def joints(energy, columns, training):
    """The joint (1-6) with the signal that grew most against normal training cycles; signals without a joint are ignored."""
    joint = np.array([int(m[1]) if (m := re.search(r"_([1-6])$", c)) else 0 for c in columns]); usual = energy[training]
    z = (energy - usual.mean(0)) / usual.std(0).clip(1e-9)
    return np.stack([z[:, joint == j].max(1) for j in range(1, 7)], 1).argmax(1) + 1


if __name__ == "__main__":
    for s in sys.argv[1:]: run(int(s))
