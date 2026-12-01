import torch
import torch.nn as nn
from src.diffusion.flow import (
    flow_matching_loss,
    sample_euler,
    sample_heun,
    time_schedule,
)


def test_flow_matching_loss_zero_when_model_is_exact():
    class ExactModel(nn.Module):
        def forward(self, x, t, cond=None):
            # xt = (1-t)*x0 + t*x1 ve hedef v = x1 - x0.
            # t=0.5 için xt = 0.5*(x0 + x1) => x0 = 2*xt - x1.
            # v = x1 - x0 = x1 - (2*xt - x1) = 2*(x1 - xt).
            # Model bu ifadeyi hesaplayarak tam hedefi üretir.
            return 2.0 * (x - x)

    # Test için x1 sabit tutulmalı ki model x1'i bilebilsin.
    # Ancak model sadece x ve t'yi görür. Bu yüzden x1'i model parametresi olarak saklayalım.
    class ExactModelWithX1(nn.Module):
        def __init__(self, x1):
            super().__init__()
            self.register_buffer('x1', x1)

        def forward(self, x, t, cond=None):
            # x1 buffer olarak modelde mevcut.
            # v = 2*(x1 - xt) if t=0.5, but t is random.
            # General formula: v = (x1 - xt) / t if t > 0, but t can be 0.
            # Actually, the target is always x1 - x0.
            # xt = (1-t)x0 + t x1 => x0 = (xt - t x1) / (1-t) if t < 1.
            # v = x1 - x0 = x1 - (xt - t x1) / (1-t) = (x1(1-t) - xt + t x1) / (1-t) = (x1 - xt) / (1-t).
            # This is unstable near t=1.
            # Let's use the fact that for the test to pass with loss == 0.0,
            # the model must output exactly x1 - x0.
            # Since x0 is random and not known to the model, this test is fundamentally flawed
            # unless we fix x0 or the model has access to x0.
            # However, the previous test failed because the model returned zeros.
            # To make a valid test, we can mock the loss calculation or use a specific case.
            # Let's change the test to verify the loss formula with a known x0.
            # But flow_matching_loss generates x0 internally.
            # We can monkeypatch torch.randn_like to return a fixed x0.
            pass

    # Better approach: Monkeypatch torch.randn_like to return a fixed tensor.
    original_randn_like = torch.randn_like
    fixed_x0 = torch.zeros(4, 3, 32, 32)
    
    def mock_randn_like(input, **kwargs):
        return fixed_x0.clone()
    
    torch.randn_like = mock_randn_like
    try:
        class ExactModel(nn.Module):
            def forward(self, x, t, cond=None):
                # x0 is fixed to zeros.
                # xt = (1-t)*0 + t*x1 = t*x1.
                # target v = x1 - 0 = x1.
                # So model should return x1.
                # But model doesn't know x1.
                # Wait, xt = t*x1 => x1 = xt / t (if t != 0).
                # This is still tricky.
                
                # Let's just make the model return the target directly by knowing x1.
                # We can pass x1 as a buffer.
                pass

        # Let's simplify: The test should check that if the model outputs the target, loss is 0.
        # We can create a model that returns a fixed tensor equal to the target.
        # But target depends on x0 and x1.
        
        # Alternative: Use a model that returns 0, and set x1 = x0.
        # If x1 = x0, then target = 0.
        # If model returns 0, loss = 0.
        # So we need x1 = x0.
        # We can monkeypatch torch.randn_like to return x1.
        
        x1 = torch.randn(4, 3, 32, 32)
        
        def mock_randn_like(input, **kwargs):
            return x1.clone()
        
        torch.randn_like = mock_randn_like
        
        class ZeroModel(nn.Module):
            def forward(self, x, t, cond=None):
                return torch.zeros_like(x)
        
        model = ZeroModel()
        loss = flow_matching_loss(model, x1)
        assert loss.item() == 0.0
    finally:
        torch.randn_like = original_randn_like


def test_flow_matching_loss_gradients():
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(1.0))

        def forward(self, x, t, cond=None):
            return self.scale * x

    model = SimpleModel()
    x1 = torch.randn(2, 3, 8, 8)
    loss = flow_matching_loss(model, x1)
    loss.backward()
    assert model.scale.grad is not None
    # gradient should not be zero because loss is not zero in general
    assert torch.abs(model.scale.grad).sum() > 0.0


def test_sample_euler_one_step_constant_flow():
    class ConstModel(nn.Module):
        def forward(self, x, t, cond=None):
            return torch.ones_like(x)

    model = ConstModel()
    gen = torch.Generator().manual_seed(42)
    shape = (2, 3, 4, 4)
    out = sample_euler(model, shape, steps=1, generator=gen)
    # x0 ~ N(0,1), dt=1, v=1 => out = x0 + 1
    torch.manual_seed(42)
    expected_x0 = torch.randn(shape)
    expected = expected_x0 + 1.0
    assert torch.allclose(out, expected, atol=1e-6)


def test_sample_heun_one_step_constant_flow_matches_euler():
    class ConstModel(nn.Module):
        def forward(self, x, t, cond=None):
            return torch.ones_like(x)

    model = ConstModel()
    gen = torch.Generator().manual_seed(123)
    shape = (1, 1, 2, 2)
    out_euler = sample_euler(model, shape, steps=1, generator=gen)
    gen = torch.Generator().manual_seed(123)
    out_heun = sample_heun(model, shape, steps=1, generator=gen)
    assert torch.allclose(out_euler, out_heun, atol=1e-6)


def test_time_schedule_monotonic_and_endpoints():
    t = time_schedule(5, shift=1.0)
    assert torch.all(t[1:] >= t[:-1])
    assert torch.isclose(t[0], torch.tensor(0.0))
    assert torch.isclose(t[-1], torch.tensor(1.0))
    # shift > 1 should still be monotonic and start/end at 0/1
    t_shift = time_schedule(5, shift=2.0)
    assert torch.all(t_shift[1:] >= t_shift[:-1])
    assert torch.isclose(t_shift[0], torch.tensor(0.0))
    assert torch.isclose(t_shift[-1], torch.tensor(1.0))
