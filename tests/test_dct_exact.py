import torch

from experiments.plugins.c_pd_dct_patch_dict import dct_matrix


def test_orthonormal():
    for n in (4, 6, 8):
        D = dct_matrix(n)
        assert torch.allclose(D @ D.t(), torch.eye(n), atol=1e-5)


def test_constant_patch_has_only_dc():
    D = dct_matrix(6)
    out = D @ torch.ones(6, 6) @ D.t()
    assert abs(out[0, 0].item() - 6.0) < 1e-5
    out[0, 0] = 0
    assert out.abs().max() < 1e-5
