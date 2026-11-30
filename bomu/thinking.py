"""Layer 2: turn understanding-layer features into a small set of concept tokens.

Token 0 is the predicted class distribution (what is in the image); tokens 1..16
are the 4x4 feature-map cells (where it is). All are computed without labels once
the understanding layer is trained.
"""
import torch
import torch.nn.functional as F

from .data import normalize

TOKEN_DIM = 512
NUM_TOKENS = 17


@torch.no_grad()
def concept_tokens(model, x, batch=1000):
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        feat = model.features(normalize(x[i:i + batch]))
        probs = (model.head(feat.amax((2, 3))) * 0.125).softmax(1)
        # Class token: probability-weighted mix of the classifier's class directions.
        cls = probs @ F.normalize(model.head.weight, dim=1)
        spatial = F.normalize(feat.flatten(2).transpose(1, 2), dim=2)
        tokens = torch.cat([cls[:, None], spatial], dim=1) * TOKEN_DIM ** 0.5
        out.append(tokens.half().cpu())
    return torch.cat(out)
