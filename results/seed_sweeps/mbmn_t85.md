# Seed sweep: mbmn_t85

Generated 2026-10-06T21:34:16+00:00 -- 5 seeds (101..105), 100 greedy episodes/target.
Completion threshold override: 0.85.

| seed | steps to solve | worst-target completion | mean F_end | depths | first gate |
|---:|---:|---:|---:|:--|:--|
| 101 | 124,928 | 0.99 | 0.9375 | 2/3/3/4 | Q0 |
| 102 | 104,448 | 0.69 | 0.8672 | 2/3/5/6 | Q0 |
| 103 | 108,544 | 0.93 | 0.9148 | 2/3/5/4 | Q1 |
| 104 | 124,928 | 1.00 | 0.9465 | 2/3/3/4 | Q0 |
| 105 | 110,592 | 0.99 | 0.9373 | 2/3/3/4 | Q0 |

**Aggregate** -- steps-to-solve median 110,592 [108,544-124,928] (0 unconverged); worst-target completion 0.990 [0.930-0.990]; mean F_end 0.937 [0.915-0.938]; depth profiles {'2/3/3/4': 3, '2/3/5/6': 1, '2/3/5/4': 1}; first-gate split {'Q0': 4, 'Q1': 1}.
