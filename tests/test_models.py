"""Every registered model: output shape, SNR on/off, param count of the SLN port."""

import pytest
import torch

from sln.models.registry import available, build_model


@pytest.mark.parametrize("name", available())
@pytest.mark.parametrize("use_snr", [False, True])
def test_forward_shape(name: str, use_snr: bool) -> None:
    m = build_model(name, num_classes=11, use_snr=use_snr).eval()
    x, snr = torch.randn(4, 2, 128), torch.rand(4, 1)
    assert m(x, snr if use_snr else None).shape == (4, 11)


def test_sln_matches_keras_param_count() -> None:
    # Keras model.summary() in legacy/Final.ipynb: 537,243 params.
    m = build_model("sln", num_classes=11, use_snr=True)
    assert sum(p.numel() for p in m.parameters()) == 537_243


def test_snr_required_when_enabled() -> None:
    m = build_model("sln", num_classes=11, use_snr=True)
    with pytest.raises(ValueError):
        m(torch.randn(2, 2, 128))


def test_sln_v2_is_much_smaller_than_sln() -> None:
    v1 = build_model("sln", num_classes=11, use_snr=False)
    v2 = build_model("sln_v2", num_classes=11, use_snr=False)
    n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert n(v2) * 3 < n(v1)  # ~129k vs ~537k


def test_sln_v2_flatten_ablation_runs() -> None:
    m = build_model("sln_v2", num_classes=11, use_snr=True, pool="flatten").eval()
    assert m(torch.randn(2, 2, 128), torch.rand(2, 1)).shape == (2, 11)
