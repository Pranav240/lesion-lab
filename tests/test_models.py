import numpy as np
import pytest
import torch

from lesionlab.config import CLASSES
from lesionlab.evaluate.gradcam import gradcam
from lesionlab.models.nets import ARMS, build, last_conv
from lesionlab.train.loop import class_weights


def test_baseline_has_the_same_size_as_the_2023_keras_model():
    """Counted by hand from the notebook's layers, with 7 outputs instead of 2."""
    conv = sum((3 * 3 * i + 1) * o for i, o in ((3, 32), (32, 64), (64, 128), (128, 256)))
    expected = 6 + conv + (256 * 2 * 2 + 1) * 512 + (512 + 1) * 7
    assert sum(p.numel() for p in build("baseline_cnn").parameters()) == expected == 916_813


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_returns_seven_logits_and_a_gradcam(arm):
    net, size = build(arm, download=False), ARMS[arm].image_size
    x = torch.randn(2, 3, size, size)
    cam, logits = gradcam(net, last_conv(arm, net), x, torch.tensor([4, 5]))
    assert logits.shape == (2, len(CLASSES))
    assert cam.shape == (2, size, size)
    assert cam.min() >= 0 and cam.max() <= 1


def test_gradcam_points_at_the_pixels_that_matter():
    """A network that only reads one corner must light up that corner."""
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 1, 1, bias=False), torch.nn.Flatten())
    net.append(torch.nn.Linear(64, 2, bias=False))
    with torch.no_grad():
        net[0].weight.fill_(1.0)
        net[2].weight.zero_()
        net[2].weight[1].fill_(1.0)
    x = torch.zeros(1, 3, 8, 8)
    x[:, :, :2, :2] = 1
    cam, _ = gradcam(net, net[0], x, torch.tensor([1]))
    assert cam[0, 0, 0] > 0.99
    assert cam[0, 5:, 5:].max() == 0


def test_unknown_arm_is_rejected():
    with pytest.raises(ValueError, match="unknown arm"):
        build("vgg")


def test_class_weights_by_hand():
    labels = np.repeat(np.arange(7), [1, 1, 1, 1, 4, 16, 1])
    w = class_weights(labels, 0.5)
    assert w[0] / w[4] == pytest.approx(2)  # four times rarer, square root, so twice the weight
    assert w[0] / w[5] == pytest.approx(4)
    assert w[labels].mean() == pytest.approx(1)
    assert class_weights(labels, 0.0) == pytest.approx(np.ones(7))


def test_class_with_no_images_is_an_error():
    with pytest.raises(ValueError, match="no training images"):
        class_weights(np.array([0, 1, 2]), 0.5)
