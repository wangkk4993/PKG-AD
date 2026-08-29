# Mapping between the reference code and the manuscript

| Manuscript component | Reference implementation |
|---|---|
| Normal-data chronological split and scaling | `src/data.py` |
| Sliding-window construction | `src/data.py` |
| Representative auxiliary abnormal responses | `src/surrogate.py` |
| RF relevance | `src/prior.py` |
| Fisher discriminability | `src/prior.py` |
| Temporal consistency, Eqs. (6)-(7) | `src/prior.py` |
| Multi-criterion fusion, Eq. (8) | `src/prior.py` |
| Importance stratification and prior assignment | `src/prior.py` |
| Input-level guidance, Eq. (9) | `src/model.py` |
| Prior-to-attention projection, Eqs. (10)-(13) | `src/model.py` |
| Prior-weighted reconstruction loss, Eq. (14) | `src/model.py` |
| Normal-only training | `src/train_eval.py` |
| Window-to-point aggregation, Eq. (16) | `src/data.py` and `src/train_eval.py` |
| Validation-only threshold, Eq. (17) | `src/train_eval.py` |
| Variable contribution, Eq. (18) | `src/train_eval.py` |

The repository focuses on the computational flow of PKG-AD. Dataset-specific industrial assets and benchmark data are intentionally not included.
