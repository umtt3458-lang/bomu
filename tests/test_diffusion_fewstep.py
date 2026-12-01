import torch
import pytest
from src.diffusion.fewstep import reflow_pairs, reflow_loss, consistency_distill_loss

class MockTeacher:
    def __init__(self):
        self.called = False
    def __call__(self, xt, t, cond=None):
        self.called = True
        return torch.zeros_like(xt)

class MockStudent(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(32 * 32 * 3, 32 * 32 * 3)
    def forward(self, xt, t, cond=None):
        return self.linear(xt.view(xt.size(0), -1)).view_as(xt)

def test_reflow_pairs():
    teacher = MockTeacher()
    x0, x1 = reflow_pairs(teacher, 2, (3, 32, 32), 4, 'cpu')
    assert x0.shape == (2, 3, 32, 32)
    assert x1.shape == (2, 3, 32, 32)
    assert teacher.called

def test_reflow_loss():
    student = MockStudent()
    x0 = torch.randn(2, 3, 32, 32)
    x1 = torch.randn(2, 3, 32, 32)
    loss = reflow_loss(student, x0, x1)
    assert isinstance(loss, torch.Tensor)
    assert loss.shape == torch.Size([])
    loss.backward()  # Check if gradients are computed

def test_consistency_distill_loss():
    student = MockStudent()
    ema_student = MockStudent()
    teacher = MockTeacher()
    x1 = torch.randn(2, 3, 32, 32)
    loss = consistency_distill_loss(student, ema_student, teacher, x1)
    assert isinstance(loss, torch.Tensor)
    assert loss.shape == torch.Size([])
    loss.backward()  # Check if gradients are computed for student, not ema_student
    for p in ema_student.parameters():
        assert p.grad is None

if __name__ == '__main__':
    pytest.main(["-v", __file__])