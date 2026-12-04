"""Input-feature masks for the furniture-invariance feature-design test (cycle 16). Applied identically to bank and query."""
import numpy as np, torch

MASKS = ("none", "zero_early_E", "drop_N", "drop_E", "only_C", "zero_late_E")


def mask_np(E, C, N, mask):
    if mask == "none":
        return E, C, N
    E, C, N = np.array(E, copy=True), np.array(C, copy=True), np.array(N, copy=True); T = E.shape[-1]
    if mask == "zero_early_E": E[..., : T // 2] = 0
    elif mask == "zero_late_E": E[..., T // 2 :] = 0
    elif mask == "drop_N": N[...] = 0
    elif mask == "drop_E": E[...] = 0
    elif mask == "only_C": E[...] = 0; N[...] = 0
    elif mask != "none": raise ValueError(mask)
    return E, C, N


def mask_t(E, C, N, mask):
    if mask == "none": return E, C, N
    E, C, N = E.clone(), C.clone(), N.clone(); T = E.shape[-1]
    if mask == "zero_early_E": E[..., : T // 2] = 0
    elif mask == "zero_late_E": E[..., T // 2 :] = 0
    elif mask == "drop_N": N.zero_()
    elif mask == "drop_E": E.zero_()
    elif mask == "only_C": E.zero_(); N.zero_()
    return E, C, N
