import numpy as np
import pytest
import torch

from puntuacion.rnn import N_CLASES, RNNMultitarea, recortar


def modelo(bidireccional, capas=2):
    torch.manual_seed(0)
    E = np.random.default_rng(0).normal(size=(50, 16)).astype(np.float32)
    return RNNMultitarea(E, h=8, capas=capas, dropout=0.0, bidireccional=bidireccional).eval()


@pytest.mark.parametrize("bidireccional", [False, True])
def test_formas_de_salida(bidireccional):
    x = torch.tensor([[5, 6, 7, 8], [9, 10, 0, 0]])
    z = modelo(bidireccional)(x, torch.tensor([4, 2]))
    for tarea, n in N_CLASES.items():
        assert z[tarea].shape == (2, 4, n)


@pytest.mark.parametrize("bidireccional", [False, True])
def test_el_padding_no_cambia_la_salida(bidireccional):
    m = modelo(bidireccional)
    corta = m(torch.tensor([[5, 6, 7]]), torch.tensor([3]))
    con_relleno = m(torch.tensor([[5, 6, 7, 0, 0]]), torch.tensor([3]))
    for tarea in N_CLASES:
        torch.testing.assert_close(corta[tarea], con_relleno[tarea][:, :3])


def test_recortar_alinea_el_shift():
    logits = {t: torch.arange(6.0).view(1, 6, 1).expand(1, 6, n) for t, n in N_CLASES.items()}
    z = recortar(logits, k=2, T=4)
    assert z["fin"].shape == (1, 4, 4)
    assert z["fin"][0, :, 0].tolist() == [2.0, 3.0, 4.0, 5.0]
