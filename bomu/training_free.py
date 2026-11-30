"""Training-free understanding layer: patch dictionary + closed-form ridge probe.

Nothing is learned by gradient descent: whitening comes from patch statistics, the
dictionary is made of real training patches and the classifier is solved exactly.
"""
import torch
import torch.nn.functional as F


def build_filters(x, size, atoms, samples=100000, eps=0.01):
    """Pick random patches as atoms and fold ZCA whitening into convolution filters."""
    g = torch.Generator().manual_seed(size)
    img = torch.randint(0, len(x), (samples,), generator=g)
    pos = torch.randint(0, (33 - size) ** 2, (samples,), generator=g)
    cols = []
    for i in range(0, samples, 2000):
        every = F.unfold(x[img[i:i + 2000].to(x.device)], size)
        row = torch.arange(len(every), device=x.device)
        cols.append(every[row, :, pos[i:i + 2000].to(x.device)])
    p = torch.cat(cols)
    p = p - p.mean(0)
    values, vectors = torch.linalg.eigh((p.T @ p / len(p)).double())
    white = (vectors @ torch.diag((values.clamp(min=0) + eps).rsqrt()) @ vectors.T).float()
    chosen = F.normalize(p[:atoms] @ white, dim=1)
    return (chosen @ white).reshape(atoms, 3, size, size)


@torch.no_grad()
def features(x, banks, batch=250, grid=3):
    out = []
    for i in range(0, len(x), batch):
        xb, parts = x[i:i + batch], []
        for filters, bias in banks:
            r = F.conv2d(xb, filters)
            for signed in (r, -r):
                parts.append(F.adaptive_avg_pool2d(F.relu(signed - bias), grid).flatten(1))
        out.append(torch.cat(parts, 1))
    return torch.cat(out)


@torch.no_grad()
def evaluate(x, y, x_test, y_test, atoms=(400, 400), sizes=(4, 6),
             lams=(1.0, 10.0, 100.0)):
    """Choose lambda on the last 5000 training images, then score the test set once."""
    banks = [(build_filters(x[:45000], s, k), 0.5) for s, k in zip(sizes, atoms)]
    # Add the horizontally mirrored training images.
    f = torch.cat([features(x, banks).cpu(), features(x.flip(-1), banks).cpu()])
    mean, std = f.mean(0), f.std(0) + 1e-3
    f = (f - mean) / std
    f = torch.cat([f, torch.ones(len(f), 1)], 1)
    labels = torch.cat([y, y]).cpu()
    n = len(x)
    fit = torch.cat([torch.arange(n - 5000), n + torch.arange(n - 5000)])
    val = torch.arange(n - 5000, n)

    def solve(index, lam):
        # Move the features to the GPU in chunks to keep memory use low.
        device, d = x.device, f.size(1)
        a = torch.zeros(d, d, device=device, dtype=torch.float64)
        b = torch.zeros(d, 10, device=device, dtype=torch.float64)
        for chunk in index.split(2000):
            fb = f[chunk].to(device).double()
            a += fb.T @ fb
            b += fb.T @ F.one_hot(labels[chunk], 10).to(device).double()
        a.diagonal().add_(lam)
        return torch.linalg.solve(a, b).float().cpu()

    scores = {}
    for lam in lams:
        w = solve(fit, lam)
        scores[lam] = ((f[val] @ w).argmax(1) == labels[val]).float().mean().item()
        print(f"[training-free] lambda {lam} validation {scores[lam]:.4f}", flush=True)
    w = solve(torch.arange(len(f)), max(scores, key=scores.get))

    ft = [(features(v, banks).cpu() - mean) / std for v in (x_test, x_test.flip(-1))]
    logits = sum(torch.cat([t, torch.ones(len(t), 1)], 1) @ w for t in ft)
    acc = (logits.argmax(1) == y_test.cpu()).float().mean().item()
    print(f"[training-free] test accuracy {acc:.4f}", flush=True)
    return acc
