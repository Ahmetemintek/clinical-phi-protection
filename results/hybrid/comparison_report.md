# Hybrid PHI detection: comparison on ASQ-PHI

Strict one-to-one exact match on `(start, end, standardized_label)`, same four excluded records (22, 134, 149, 568), unmapped predictions excluded from the metrics. Baseline figures are read from the saved evaluation files; they are not hardcoded. Hybrid strategies all consume the same saved Presidio and OBI word-level predictions.

## Overall

| System | TP | FP | FN | Precision | Recall | F1 | Mapped | Unmapped | Hard-neg mapped FP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Presidio | 1451 | 1960 | 1506 | 0.425 | 0.491 | 0.456 | 3411 | 510 | 333 |
| OBI pipeline | 83 | 5348 | 2874 | 0.015 | 0.028 | 0.020 | 5431 | 1634 | 101 |
| OBI word-level | 1541 | 1253 | 1416 | 0.552 | 0.521 | 0.536 | 2794 | 1756 | 87 |
| simple_union | 2223 | 2983 | 734 | 0.427 | 0.752 | 0.545 | 5206 | 1921 | 353 |
| overlap_based | 2199 | 1365 | 758 | 0.617 | 0.744 | 0.674 | 3564 | 918 | 342 |
| detector_priority | 2094 | 1674 | 863 | 0.556 | 0.708 | 0.623 | 3768 | 2266 | 344 |
| confidence_based | 1594 | 1342 | 1363 | 0.543 | 0.539 | 0.541 | 2936 | 1802 | 168 |

## Per-category F1

| Category | Support | Presidio | OBI pipeline | OBI word-level | simple_union | overlap_based | detector_priority | confidence_based |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ACCOUNT_NUMBER | 4 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| CERTIFICATE_LICENSE_NUMBER | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| DATE | 802 | 0.337 | 0.000 | 0.734 | 0.466 | 0.631 | 0.507 | 0.716 |
| EMAIL_ADDRESS | 31 | 0.984 | 0.000 | 0.000 | 0.583 | 0.912 | 0.984 | 0.984 |
| FAX_NUMBER | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| GEOGRAPHIC_LOCATION | 822 | 0.296 | 0.059 | 0.752 | 0.724 | 0.741 | 0.738 | 0.746 |
| HEALTH_PLAN_BENEFICIARY_NUMBER | 91 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| IP_ADDRESS | 1 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| MEDICAL_RECORD_NUMBER | 301 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| NAME | 810 | 0.844 | 0.005 | 0.324 | 0.658 | 0.847 | 0.843 | 0.323 |
| PHONE_NUMBER | 45 | 0.846 | 0.000 | 0.000 | 0.381 | 0.765 | 0.693 | 0.000 |
| SOCIAL_SECURITY_NUMBER | 33 | 0.244 | 0.000 | 0.000 | 0.244 | 0.177 | 0.244 | 0.000 |
| UNIQUE_IDENTIFIER | 14 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Per-category TP / FP / FN for the four hybrid strategies

### simple_union

| Category | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACCOUNT_NUMBER | 4 | 0 | 0 | 4 | – | 0.000 | 0.000 |
| CERTIFICATE_LICENSE_NUMBER | 1 | 0 | 0 | 1 | – | 0.000 | 0.000 |
| DATE | 802 | 797 | 1825 | 5 | 0.304 | 0.994 | 0.466 |
| EMAIL_ADDRESS | 31 | 30 | 42 | 1 | 0.417 | 0.968 | 0.583 |
| FAX_NUMBER | 2 | 0 | 0 | 2 | – | 0.000 | 0.000 |
| GEOGRAPHIC_LOCATION | 822 | 623 | 276 | 199 | 0.693 | 0.758 | 0.724 |
| HEALTH_PLAN_BENEFICIARY_NUMBER | 91 | 0 | 0 | 91 | – | 0.000 | 0.000 |
| IP_ADDRESS | 1 | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| MEDICAL_RECORD_NUMBER | 301 | 0 | 0 | 301 | – | 0.000 | 0.000 |
| NAME | 810 | 717 | 652 | 93 | 0.524 | 0.885 | 0.658 |
| PHONE_NUMBER | 45 | 44 | 142 | 1 | 0.237 | 0.978 | 0.381 |
| SOCIAL_SECURITY_NUMBER | 33 | 11 | 46 | 22 | 0.193 | 0.333 | 0.244 |
| UNIQUE_IDENTIFIER | 14 | 0 | 0 | 14 | – | 0.000 | 0.000 |

### overlap_based

| Category | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACCOUNT_NUMBER | 4 | 0 | 0 | 4 | – | 0.000 | 0.000 |
| CERTIFICATE_LICENSE_NUMBER | 1 | 0 | 0 | 1 | – | 0.000 | 0.000 |
| DATE | 802 | 789 | 909 | 13 | 0.465 | 0.984 | 0.631 |
| EMAIL_ADDRESS | 31 | 26 | 0 | 5 | 1.000 | 0.839 | 0.912 |
| FAX_NUMBER | 2 | 0 | 0 | 2 | – | 0.000 | 0.000 |
| GEOGRAPHIC_LOCATION | 822 | 618 | 229 | 204 | 0.730 | 0.752 | 0.741 |
| HEALTH_PLAN_BENEFICIARY_NUMBER | 91 | 0 | 0 | 91 | – | 0.000 | 0.000 |
| IP_ADDRESS | 1 | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| MEDICAL_RECORD_NUMBER | 301 | 0 | 0 | 301 | – | 0.000 | 0.000 |
| NAME | 810 | 714 | 162 | 96 | 0.815 | 0.881 | 0.847 |
| PHONE_NUMBER | 45 | 44 | 26 | 1 | 0.629 | 0.978 | 0.765 |
| SOCIAL_SECURITY_NUMBER | 33 | 7 | 39 | 26 | 0.152 | 0.212 | 0.177 |
| UNIQUE_IDENTIFIER | 14 | 0 | 0 | 14 | – | 0.000 | 0.000 |

### detector_priority

| Category | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACCOUNT_NUMBER | 4 | 0 | 0 | 4 | – | 0.000 | 0.000 |
| CERTIFICATE_LICENSE_NUMBER | 1 | 0 | 0 | 1 | – | 0.000 | 0.000 |
| DATE | 802 | 672 | 1177 | 130 | 0.363 | 0.838 | 0.507 |
| EMAIL_ADDRESS | 31 | 30 | 0 | 1 | 1.000 | 0.968 | 0.984 |
| FAX_NUMBER | 2 | 0 | 0 | 2 | – | 0.000 | 0.000 |
| GEOGRAPHIC_LOCATION | 822 | 621 | 241 | 201 | 0.720 | 0.755 | 0.738 |
| HEALTH_PLAN_BENEFICIARY_NUMBER | 91 | 0 | 0 | 91 | – | 0.000 | 0.000 |
| IP_ADDRESS | 1 | 1 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| MEDICAL_RECORD_NUMBER | 301 | 0 | 0 | 301 | – | 0.000 | 0.000 |
| NAME | 810 | 715 | 172 | 95 | 0.806 | 0.883 | 0.843 |
| PHONE_NUMBER | 45 | 44 | 38 | 1 | 0.537 | 0.978 | 0.693 |
| SOCIAL_SECURITY_NUMBER | 33 | 11 | 46 | 22 | 0.193 | 0.333 | 0.244 |
| UNIQUE_IDENTIFIER | 14 | 0 | 0 | 14 | – | 0.000 | 0.000 |

### confidence_based

| Category | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACCOUNT_NUMBER | 4 | 0 | 0 | 4 | – | 0.000 | 0.000 |
| CERTIFICATE_LICENSE_NUMBER | 1 | 0 | 0 | 1 | – | 0.000 | 0.000 |
| DATE | 802 | 672 | 404 | 130 | 0.625 | 0.838 | 0.716 |
| EMAIL_ADDRESS | 31 | 30 | 0 | 1 | 1.000 | 0.968 | 0.984 |
| FAX_NUMBER | 2 | 0 | 0 | 2 | – | 0.000 | 0.000 |
| GEOGRAPHIC_LOCATION | 822 | 620 | 221 | 202 | 0.737 | 0.754 | 0.746 |
| HEALTH_PLAN_BENEFICIARY_NUMBER | 91 | 0 | 0 | 91 | – | 0.000 | 0.000 |
| IP_ADDRESS | 1 | 0 | 0 | 1 | – | 0.000 | 0.000 |
| MEDICAL_RECORD_NUMBER | 301 | 0 | 0 | 301 | – | 0.000 | 0.000 |
| NAME | 810 | 272 | 602 | 538 | 0.311 | 0.336 | 0.323 |
| PHONE_NUMBER | 45 | 0 | 115 | 45 | 0.000 | 0.000 | 0.000 |
| SOCIAL_SECURITY_NUMBER | 33 | 0 | 0 | 33 | – | 0.000 | 0.000 |
| UNIQUE_IDENTIFIER | 14 | 0 | 0 | 14 | – | 0.000 | 0.000 |

## Ranking

Highest hybrid F1 on this evaluation is **overlap_based** (F1 0.674, P 0.617, R 0.744).
OBI word-level F1 is 0.536; Presidio F1 is 0.456.

## Notes

- `simple_union` keeps both detectors' spans except exact duplicates, so overlapping near-matches (for example `Anna S.` vs `Anna S`) both remain and the extra span is an FP.
- `overlap_based` unions overlapping character ranges and will over-merge distinct entities; disagreed labels become unmapped conflicts.
- `detector_priority` uses the experimental per-category detector table; it does not merge spans.
- `confidence_based` compares Presidio and OBI scores directly even though they are not calibrated; OBI softmax scores are typically near 1.0, so this strategy often prefers OBI on overlaps.
- Unmapped original labels (Presidio driver licence / bank numbers; OBI ID, AGE, PATORG) stay unmapped.
- Masking is not implemented; resolved entities are the intended input to a future masking step.
