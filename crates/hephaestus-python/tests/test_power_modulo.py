import numpy as np
import pytest

import pyhephaestus as hp


@pytest.fixture(params=("wgpu", "cuda"))
def power_array(request):
    try:
        device = hp.Device(request.param)
    except RuntimeError as error:
        pytest.skip(f"{request.param} backend unavailable: {error}")
    return hp.Array([2.0, 3.0], device)


def test_pow_rejects_modulo(power_array) -> None:
    with pytest.raises(TypeError):
        pow(power_array, 2.0, 5)


def test_reflected_pow_rejects_modulo(power_array) -> None:
    with pytest.raises(TypeError):
        pow(2, power_array, 5)


def test_two_argument_pow_is_unchanged(power_array) -> None:
    np.testing.assert_allclose(pow(power_array, 2.0).to_numpy(), [4.0, 9.0])
    np.testing.assert_allclose(hp.pow(power_array, 2.0).to_numpy(), [4.0, 9.0])
    np.testing.assert_allclose(pow(2, power_array).to_numpy(), [4.0, 8.0])
