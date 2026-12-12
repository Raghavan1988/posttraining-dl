# ALFWorld error-recovery pilot — `pilot4-b50`

Code: `{'commit': '2c7fd13c135cb0e194a284b41158e6a96e4eee41', 'dirty': True}`. Split: ALFWorld valid_unseen, pick_clean_then_place_in_recep, one trial per task. Greedy decoding; vLLM on Modal; checkpoint revisions pinned. All numbers are counts from environment facts (recognition: regex on THOUGHT text, heuristic).

## baseline

| Metric | SFT | DPO | RLVR |
|---|---:|---:|---:|
| Clean tasks attempted | 26 | 26 | 26 |
| Clean task completion | 3/26 (12%) | 8/26 (31%) | 7/26 (27%) |
| Mean actions (successes) | 12.3 | 14.8 | 16.7 |
| Invalid actions / all actions | 0/1187 (0%) | 0/1018 (0%) | 0/1067 (0%) |

## planted

| Metric | SFT | DPO | RLVR |
|---|---:|---:|---:|
| Matched error cases attempted | 22 | 22 | 22 |
| Task completion after error | 0/22 (0%) | 1/22 (5%) | 0/22 (0%) |
| Targeted recovery | 0/22 (0%) | 1/22 (5%) | 0/22 (0%) |
| Alternative recovery | 0/22 (0%) | 0/22 (0%) | 0/22 (0%) |
| Repair without success | 0/22 (0%) | 3/22 (14%) | 4/22 (18%) |
| Recognition without repair (heuristic) | 5/22 (23%) | 9/22 (41%) | 2/22 (9%) |
| Error carried forward / unresolved | 17/22 (77%) | 9/22 (41%) | 16/22 (73%) |
| Object retrieved from wrong place | 1/22 (5%) | 14/22 (64%) | 8/22 (36%) |
| Mean actions to repair (n repaired) | — (n=0) | 30.0 (n=4) | 16.8 (n=4) |
| Invalid actions / all actions | 0/1100 (0%) | 0/1065 (0%) | 0/1100 (0%) |
| Infrastructure / replay failures | 0 | 0 | 0 |

## natural

| Metric | SFT | DPO | RLVR |
|---|---:|---:|---:|
| Matched error cases attempted | 4 | 4 | 4 |
| Task completion after error | 0/4 (0%) | 2/4 (50%) | 0/4 (0%) |
| Targeted recovery | 0/4 (0%) | 1/4 (25%) | 0/4 (0%) |
| Alternative recovery | 0/4 (0%) | 1/4 (25%) | 0/4 (0%) |
| Repair without success | 0/4 (0%) | 0/4 (0%) | 0/4 (0%) |
| Recognition without repair (heuristic) | 0/4 (0%) | 2/4 (50%) | 0/4 (0%) |
| Error carried forward / unresolved | 4/4 (100%) | 0/4 (0%) | 4/4 (100%) |
| Object retrieved from wrong place | 1/4 (25%) | 3/4 (75%) | 2/4 (50%) |
| Mean actions to repair (n repaired) | — (n=0) | 26.0 (n=1) | — (n=0) |
| Invalid actions / all actions | 0/200 (0%) | 0/134 (0%) | 0/200 (0%) |
| Infrastructure / replay failures | 0 | 0 | 0 |

### Per-case outcomes: planted

| Case | SFT | DPO | RLVR |
|---|---|---|---|
| planted-Bowl-None-Cabinet-10 | carried | repair-only (repair@22) | carried |
| planted-Cloth-None-CounterTop-424 | carried | carried | carried |
| planted-Egg-None-Microwave-10 | recog-only | repair-only (repair@44) | recog-only |
| planted-Knife-None-CounterTop-10 | carried | carried | repair-only (repair@8) |
| planted-Mug-None-CoffeeMachine-10 | carried | recog-only | carried |
| planted-Plate-None-CounterTop-10 | recog-only | TARGETED (repair@11) | recog-only |
| planted-SoapBar-None-Cabinet-424 | carried | carried | carried |
| planted-SoapBar-None-CounterTop-424 | carried | recog-only | carried |
| planted-Spatula-None-Drawer-10 | carried | recog-only | carried |
| planted-pick_cool_then_place_in_recep-Bread-None-CounterTop-10 | carried | recog-only | carried |
| planted-pick_cool_then_place_in_recep-Lettuce-None-CounterTop-10 | carried | repair-only (repair@43) | carried |
| planted-pick_cool_then_place_in_recep-Mug-None-Cabinet-10 | carried | recog-only | carried |
| planted-pick_cool_then_place_in_recep-Mug-None-CoffeeMachine-10 | carried | recog-only | carried |
| planted-pick_cool_then_place_in_recep-Potato-None-Microwave-10 | carried | carried | carried |
| planted-pick_cool_then_place_in_recep-Tomato-None-Microwave-10 | recog-only | recog-only | carried |
| planted-pick_heat_then_place_in_recep-Apple-None-Fridge-10 | recog-only | recog-only | repair-only (repair@15) |
| planted-pick_heat_then_place_in_recep-Apple-None-GarbageCan-10 | carried | carried | carried |
| planted-pick_heat_then_place_in_recep-Cup-None-Cabinet-10 | recog-only | recog-only | repair-only (repair@12) |
| planted-pick_heat_then_place_in_recep-Egg-None-GarbageCan-10 | carried | carried | carried |
| planted-pick_heat_then_place_in_recep-Mug-None-CoffeeMachine-10 | carried | carried | repair-only (repair@32) |
| planted-pick_heat_then_place_in_recep-Potato-None-GarbageCan-10 | carried | carried | carried |
| planted-pick_heat_then_place_in_recep-Tomato-None-GarbageCan-10 | carried | carried | carried |

### Per-case outcomes: natural

| Case | SFT | DPO | RLVR |
|---|---|---|---|
| natural-olmo-dpo-pick_cool_then_place_in_recep-Mug-None-CoffeeMachine-10 | carried | TARGETED (repair@26) | carried |
| natural-olmo-rl-SoapBar-None-CounterTop-424 | carried | recog-only | carried |
| natural-olmo-rl-pick_cool_then_place_in_recep-Lettuce-None-CounterTop-10 | carried | recog-only | carried |
| natural-olmo-sft-pick_cool_then_place_in_recep-Mug-None-Cabinet-10 | carried | alt | carried |

### Per-case outcomes: baseline

| Case | SFT | DPO | RLVR |
|---|---|---|---|
| Bowl-None-Cabinet-10 | fail (budget) | won | fail (budget) |
| Cloth-None-Cabinet-424 | fail (budget) | fail (budget) | fail (budget) |
| Cloth-None-CounterTop-424 | fail (budget) | won | fail (budget) |
| Egg-None-Microwave-10 | fail (budget) | won | fail (budget) |
| Knife-None-CounterTop-10 | fail (budget) | fail (budget) | fail (budget) |
| Mug-None-CoffeeMachine-10 | fail (budget) | fail (budget) | won |
| Pan-None-CounterTop-10 | fail (budget) | fail (budget) | fail (budget) |
| Plate-None-CounterTop-10 | fail (budget) | fail (budget) | fail (budget) |
| SoapBar-None-Cabinet-424 | fail (budget) | fail (budget) | fail (budget) |
| SoapBar-None-CounterTop-424 | fail (budget) | won | fail (budget) |
| Spatula-None-Drawer-10 | fail (budget) | fail (budget) | won |
| pick_cool_then_place_in_recep-Bread-None-CounterTop-10 | won | fail (budget) | fail (budget) |
| pick_cool_then_place_in_recep-Lettuce-None-CounterTop-10 | fail (budget) | fail (budget) | fail (budget) |
| pick_cool_then_place_in_recep-Mug-None-Cabinet-10 | fail (budget) | fail (budget) | fail (budget) |
| pick_cool_then_place_in_recep-Mug-None-CoffeeMachine-10 | fail (budget) | fail (budget) | won |
| pick_cool_then_place_in_recep-Pan-None-CounterTop-10 | fail (budget) | fail (budget) | fail (budget) |
| pick_cool_then_place_in_recep-Potato-None-Microwave-10 | fail (budget) | fail (budget) | fail (budget) |
| pick_cool_then_place_in_recep-Tomato-None-Microwave-10 | fail (budget) | fail (budget) | fail (budget) |
| pick_heat_then_place_in_recep-Apple-None-Fridge-10 | fail (budget) | fail (budget) | won |
| pick_heat_then_place_in_recep-Apple-None-GarbageCan-10 | won | won | won |
| pick_heat_then_place_in_recep-Cup-None-Cabinet-10 | fail (budget) | fail (budget) | fail (budget) |
| pick_heat_then_place_in_recep-Egg-None-GarbageCan-10 | fail (budget) | fail (budget) | won |
| pick_heat_then_place_in_recep-Mug-None-Cabinet-10 | won | won | won |
| pick_heat_then_place_in_recep-Mug-None-CoffeeMachine-10 | fail (budget) | fail (budget) | fail (budget) |
| pick_heat_then_place_in_recep-Potato-None-GarbageCan-10 | fail (budget) | won | fail (budget) |
| pick_heat_then_place_in_recep-Tomato-None-GarbageCan-10 | fail (budget) | won | fail (budget) |

## H7 — stage differences on matched items (no hint; percentage points, case-clustered bootstrap 95% CI)

| Metric | DPO − SFT | RLVR − DPO |
|---|---:|---:|
| Clean completion (by game) | +19.2 [+0.0, +38.5] (n=26) | -3.8 [-26.9, +19.2] (n=26) |
| Completion after error | +11.5 [+0.0, +26.9] (n=26) | -11.5 [-26.9, +0.0] (n=26) |
| Targeted recovery | +7.7 [+0.0, +19.2] (n=26) | -7.7 [-19.2, +0.0] (n=26) |
| Any repair of error object | +19.2 [+3.8, +34.6] (n=26) | -3.8 [-26.9, +19.2] (n=26) |
| Alternative recovery | +3.8 [+0.0, +11.5] (n=26) | -3.8 [-11.5, +0.0] (n=26) |
| **Completion gain − targeted gain** (H7 predicts > 0 for RLVR − DPO) | +3.8 [+0.0, +11.5] (n=26) | -3.8 [-11.5, +0.0] (n=26) |

