# Cliffs and Slopes checker result

Analysis followed `PREREG.md` without changing its thresholds or decision rules. The test set contains 9,130 pairs from 399 seeds; confidence intervals use the pre-registered 2,000-replicate seed-cluster bootstrap.

## Primary result

Wrong reuse is the share of MISS pairs reused at the cutoff calibrated to 70% HIT reuse.

| Arm | Wrong reuse | 95% CI | Test HIT reuse |
|---|---:|---:|---:|
| `cos` | 27.742% | [26.040%, 29.401%] | 68.201% |
| `cosbge` | 28.198% | [26.241%, 30.153%] | 69.278% |
| `xenc` | 10.218% | [9.112%, 11.345%] | 68.666% |
| `nli` | **0.296%** | [0.157%, 0.455%] | 67.589% |
| `laya` | 1.388% | [1.029%, 1.757%] | 68.391% |

**Verdict: NLI CONFIRMED.** NLI's wrong-reuse rate is lower than Laya's. The paired difference, NLI minus Laya, is -1.092 percentage points with 95% CI [-1.487, -0.707], entirely below zero. This satisfies the pre-registered NLI-confirmed rule and does not satisfy the method-alive rule.

## Ranking consistency and benchmark gap

The Cliffs order is `nli < laya < xenc < cos < cosbge`. It does not exactly match the ASQA order, `nli < laya < xenc < cosbge < cos`: only the two cosine baselines swap places. Spearman correlation is 0.900.

The benchmark gap is ASQA wrong reuse divided by Cliffs wrong reuse at 70%; values above 1 mean the arm had more wrong reuse on ASQA.

| Arm | ASQA wrong reuse | Cliffs wrong reuse | ASQA / Cliffs |
|---|---:|---:|---:|
| `cos` | 39.300% | 27.742% | 1.417× |
| `cosbge` | 24.000% | 28.198% | 0.851× |
| `xenc` | 9.400% | 10.218% | 0.920× |
| `nli` | 0.800% | 0.296% | 2.704× |
| `laya` | 4.300% | 1.388% | 3.097× |

## Secondary cutoffs and groups

| Arm | Wrong reuse at 50% | Wrong reuse at 90% | Slope reuse (N1-N2) | Cliff reuse (N3-N6) |
|---|---:|---:|---:|---:|
| `cos` | 17.183% | 54.779% | 21.053% | 31.147% |
| `cosbge` | 14.679% | 54.210% | 24.426% | 30.117% |
| `xenc` | 4.142% | 26.991% | 12.821% | 8.894% |
| `nli` | 0.046% | 3.141% | 0.270% | 0.309% |
| `laya` | 0.614% | 5.189% | 1.080% | 1.545% |

At the cutoff selected for at most 5% calibration wrong reuse, test wrong reuse / HIT reuse was: `cos` 5.098% / 13.387%, `cosbge` 5.030% / 22.973%, `xenc` 4.210% / 47.551%, `nli` 4.779% / 91.554%, and `laya` 4.597% / 87.500%.

## Per-axis reuse

P1-P3 are HIT axes, so higher reuse is desired. N1-N6 are MISS axes, so lower reuse is desired.

| Arm | P1 | P2 | P3 surface noise | N1 | N2 | N3 | N4 | N5 | N6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cos` | 79.609% | 78.127% | 46.509% | 8.112% | 35.786% | 27.310% | 51.147% | 36.963% | 9.626% |
| `cosbge` | 79.356% | 76.241% | 51.954% | 10.393% | 40.404% | 31.862% | 44.669% | 32.808% | 11.497% |
| `xenc` | 83.523% | 67.253% | 55.029% | 1.901% | 25.253% | 10.897% | 7.557% | 14.327% | 3.209% |
| `nli` | 73.106% | 69.767% | 59.769% | 0.507% | 0.000% | 0.966% | 0.000% | 0.143% | 0.134% |
| `laya` | 71.654% | 69.453% | **63.997%** | 0.887% | 1.299% | 1.931% | 1.889% | 1.862% | 0.535% |

On P3, the benchmark's existing surface-noise axis, Laya retains 63.997% reuse versus NLI's 59.769%, while NLI has lower wrong reuse on every MISS group overall. This is descriptive and does not alter the pre-registered verdict.