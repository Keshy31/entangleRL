# Seed sweep: mbmn_t80

Generated 2026-10-06T21:33:54+00:00 -- 5 seeds (101..105), 100 greedy episodes/target.
Completion threshold override: 0.8.

| seed | steps to solve | worst-target completion | mean F_end | depths | first gate |
|---:|---:|---:|---:|:--|:--|
| 101 | 106,496 | 1.00 | 0.9273 | 2/3/5/6 | Q1 |
| 102 | 100,352 | 1.00 | 0.9273 | 2/3/5/6 | Q0 |
| 103 | 108,544 | 0.98 | 0.9163 | 2/3/5/6 | Q1 |
| 104 | 110,592 | 0.98 | 0.9163 | 2/3/5/6 | Q1 |
| 105 | 116,736 | 1.00 | 0.9465 | 2/3/3/4 | Q0 |

**Aggregate** -- steps-to-solve median 108,544 [106,496-110,592] (0 unconverged); worst-target completion 1.000 [0.980-1.000]; mean F_end 0.927 [0.916-0.927]; depth profiles {'2/3/5/6': 4, '2/3/3/4': 1}; first-gate split {'Q1': 3, 'Q0': 2}.
