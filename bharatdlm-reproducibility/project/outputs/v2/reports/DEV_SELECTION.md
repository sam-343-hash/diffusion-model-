# Dev-only selection

Twelve configurations (thresholds 0.2, 0.4, 0.6, 0.8; budgets 1, 2, 4) were evaluated on the dev split using the seed-13 checkpoint, 24 balanced records, and mask seeds 101/202/303. Test records did not participate.

The frozen rule maximized mean macro masked-character accuracy across six non-variant CGR methods, then preferred fewer mean sequence evaluations, fewer calls, lower threshold, and lower budget. The highest observed macro value was 0.1783770. At budget 1, all thresholds tied in accuracy; threshold 0.4 was selected over 0.2 because it used fewer sequence evaluations. Chosen setting: threshold 0.4, budget 1. See `DEV_GRID_CONFIGS.csv` and `DEV_SELECTION.json`.
