# Screening decision (written after screen, before confirmation)

All 36 planned screening runs completed. Mean accuracy differences in percentage
points (`diverse - random`) were:

| Dataset | 8 anchors / 3 CFE | 4 anchors / 7 CFE |
|---|---:|---:|
| AG News | +0.01 | 0.00 |
| Emotion | +7.65 | +10.50 |
| TREC | 0.00 | 0.00 |

Under the predeclared threshold, Emotion advances and the larger screening effect
freezes the 4-anchor / 7-CFE allocation for confirmation seeds 2, 3, and 4. The
screening effect is explicitly fragile: both Emotion contrasts came entirely from
seed 0, while seed 1 tied, and several students were near a dominant-class
baseline. Confirmation therefore remains necessary and the screen alone is not a
success claim.
