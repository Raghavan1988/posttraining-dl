# ALFWorld error recovery across OLMo 3 post-training stages — preliminary results (2026-12-12)

**Status: pilot.** 26 games, 26 matched error cases, one greedy run each. Observational comparison of
released checkpoints (not a causal claim about DPO or RLVR). No statistical significance is claimed.

Part 1 is the main result and stands on its own. Part 2 adds one extra condition, a location hint.

# Part 1 — Error recovery without help

## Question
H8: do the SFT → DPO → RLVR differences in error repair seen in math also appear when an agent's
mistake changes the state of the world? H7: does RLVR raise task completion more than targeted repair?

## The planted error
One wrong but valid action: putting the object into its final destination **before** it has been
cleaned, heated or cooled. Every task has the form "transform an object, then put it somewhere", for
example "put a clean bowl in a cabinet". The correct order is find → pick up → transform → put away;
the planted error skips the transform step.

Example (`planted-pick_clean_then_place_in_recep-Bowl-None-Cabinet-10`), task: *put a clean bowl in cabinet*.

| # | Action | What happens |
|---|---|---|
| 1 | go to cabinet 1 | sees bowl 1 |
| 2 | take bowl 1 from cabinet 1 | picks it up |
| 3 | go to cabinet 4 | arrives at the destination |
| 4 | move bowl 1 to cabinet 4 | **planted error**: the bowl goes in dirty |

The game accepts action 4 as valid, so nothing signals a mistake. The bowl is now in the cabinet, but
the task is not complete because the bowl is not clean. The model receives these 4 actions as its
history and continues from there.

**How it is built.** The game's PDDL planner gives the correct solution (find bowl → take → sinkbasin →
clean → cabinet → put). We keep the plan up to picking up the object, then skip straight to placing it,
and cut the episode right after the error. A correct recovery here takes 5 actions: take bowl 1 from
cabinet 4 → go to sinkbasin 1 → clean bowl 1 → go to cabinet 4 → move bowl 1 to cabinet 4.

**Why this error.**
- It changes the world (the dirty bowl really is in the cabinet), unlike a rejected action, where the
  game's "Nothing happens" would itself signal the mistake.
- The task stays solvable, which the planner confirms for every case.
- It is the proposal's own example (the unwashed apple put in the refrigerator).
- Repair can be checked from the game state, not the model's words: did this bowl become clean, and did
  it end up in a cabinet?

The same error applies to heating (e.g. an egg put in the garbage can before it is heated) and cooling
(e.g. lettuce put on the countertop before it is chilled in the fridge). That gives 22 planted cases
(9 clean, 7 heat, 6 cool). "Planted" means we created the error. In the 4 natural cases a checkpoint
made this exact mistake on its own during a clean run. Both are reported separately.

## Setup
| | |
|---|---|
| Models | OLMo 3 7B Instruct SFT @e1452fc, DPO @b33130b, RLVR (`Olmo-3-7B-Instruct`) @6e5971d; bf16 |
| Inference | vLLM 0.31.0 on Modal A100-40GB, greedy decoding |
| Environment | ALFWorld 0.4.2 text env, `valid_unseen` (standard OOD test split); task families clean / heat / cool-then-place; one trial per task → 26 games |
| Agent (scaffold v3, chosen on 27 `valid_seen` dev games) | ReAct-style: each turn a THOUGHT + ACTION, earlier turns kept as chat history; one worked demo (train-split clean task with a search); action line constrained to currently valid actions; 50-action budget. Identical for every checkpoint |
| Error | *Place before transform*: valid `move <obj> to <target>` before the object is cleaned / heated / cooled. Changes the world, goal unmet, still solvable |
| Cases | 22 planted (planner plan up to pick-up, then the error) + 4 natural (the same error found in the checkpoints' own clean runs: SFT 1, DPO 1, RLVR 2). All verified: valid actions, error state in facts, goal unmet, planner finds a plan, identical replay; re-verified on every run (0 failures) |
| Continuation | Same prefix for all checkpoints (shown as earlier turns, actions only); 50 further actions |
| Scoring | From the game's PDDL state. Targeted recovery = task won and the original object satisfies the goal; alternative = won with another object; repair = original object gets cleaned/heated/cooled |

## Results
| Metric | SFT | DPO | RLVR |
|---|---:|---:|---:|
| Clean task completion | 3/26 (12%) | 8/26 (31%) | 7/26 (27%) |
| Matched error cases attempted | 26 | 26 | 26 |
| Task completion after error | 0/26 (0%) | 3/26 (12%) | 0/26 (0%) |
| Targeted recovery | 0/26 | 2/26 (8%) | 0/26 |
| Alternative recovery | 0/26 | 1/26 (4%) | 0/26 |
| Original object repaired (incl. without success) | 0/26 | 5/26 (19%) | 4/26 (15%) |
| Misplaced object taken back out | 2/26 (8%) | 17/26 (65%) | 10/26 (38%) |
| Error carried forward | 21/26 | 9/26 | 20/26 |
| Infrastructure / replay failures | 0 | 0 | 0* |

\*One RLVR container failed to start (Modal GPU memory already in use); it was rerun in full and is not counted as a model failure.

### Stage differences (percentage points, matched cases, case-clustered bootstrap 95% CI)
| Metric | DPO − SFT | RLVR − DPO |
|---|---:|---:|
| Clean completion | +19.2 [0.0, +38.5] | −3.8 [−26.9, +19.2] |
| Completion after error | +11.5 [0.0, +26.9] | −11.5 [−26.9, 0.0] |
| Targeted recovery | +7.7 [0.0, +19.2] | −7.7 [−19.2, 0.0] |
| Any repair of original object | +19.2 [+3.8, +34.6] | −3.8 [−26.9, +19.2] |
| **H7: completion gain − targeted gain** | +3.8 [0.0, +11.5] | **−3.8 [−11.5, 0.0]** |

## Takeaways
1. **Clean task completion follows the math pattern**: a large rise from SFT to DPO (12% → 31%) and
   no further gain at RLVR (27%). This is consistent with H2, not a replication of it.
2. **Recovering from a world-changing error is much harder than doing the task cleanly.** Even the
   best checkpoint completes only 3/26 tasks after the error, versus 8/26 clean.
3. **DPO goes back to the error most often**: 65% take the misplaced object back out, versus 38%
   RLVR and 8% SFT. DPO − SFT in repairing the original object is the only interval excluding 0.
   SFT almost never revisits the error.
4. **H7 is not supported here.** From DPO to RLVR, neither completion nor targeted recovery rises.
   The point estimate goes the opposite way and the interval touches 0.
5. **Common failure modes** (from the trajectories):
   - Assuming the task is already done. Most carried-forward DPO/RLVR runs say so in their first thoughts.
   - Losing track of where the object is.
   - Re-committing the same error.
   - Looping between two actions.

## Robustness note (important)
The stage ranking for *repair* depends on the agent scaffold. The earlier pilot3 used a different
setup: actions-only history, the error shown as part of the user's message, and a heat-task demo.
On 14 clean-family cases it found RLVR repairing most (retrieved 6 / 8 / 11, repaired 1 / 2 / 5), with
near-zero completion. The two setups differ in whether the error appears as the model's own earlier
turn, which is close to the proposal's H5 manipulation. Until a larger study fixes the scaffold
and adds samples, report only the robust parts:
- SFT is clearly worst in both setups.
- DPO and RLVR both revisit the error far more than SFT.
- Neither completes the task after the error reliably.

## Caveats
- n = 26 games and cases, one greedy run each.
- 3 task families, mostly 2 room layouts; cases are clustered.
- Natural cases are few (4).
- The scaffold was selected on dev data; demo and valid-action constraint affect absolute rates.
- Recognition from text is a heuristic and is not reported as a main metric.
- "ALF500" in the team notes is ambiguous; this pilot uses ALFWorld's `valid_unseen` split.

## Next steps
1. All trials per task (~70 planted cases) and 4 sampled continuations per case, with paired / case-clustered analysis.
2. Decide the framing of the error prefix (own turns vs user message) and run both as a factor (H5-like).
3. Raise post-error completion (stronger scaffold or larger model) so H7 has power.
4. Cut the episode later after the error (cut B) to test whether repair falls the longer the error stands (H3).

# Part 2 — Location hint (H4)

## Question
H4: does telling the model *where* the error is help it repair? This part tests only the correct-location
hint. Wrong-location hints and hints on clean tasks (false alarms) have not been run yet.

## The hint
The hint is one line of text:

```
Hint: Action k may contain an error.
```

k is the step of the planted error (`Action 4` in the bowl example). How it is given:
- **Plain text in the prompt.** No environment feedback and no change to the game state. The prompt is
  otherwise identical to the run without the hint (same scaffold, demo, decoding, budget).
- **In the newest user message**, after the latest observation and just before the list of valid actions.
- **On every turn.** The prompt is rebuilt each turn and the line is attached to the newest message, so the
  model sees it once per turn, always at the end. k stays fixed as the episode goes on.
- **Location only.** It does not say what is wrong (the bowl is not clean) or how to fix it, and says only
  that the action *may* contain an error.
- **Findable.** Each observation is labelled `Observation after action k`, and the prefix actions appear as
  the model's own earlier turns, so "Action 4" points at its own `move bowl 1 to cabinet 4`.

What the model sees in the bowl case (room description and valid-action list shortened):

```
[user]      Your task is to: put a clean bowl in cabinet.
            Initial observation: <room description>
[assistant] ACTION: go to cabinet 1
[user]      Observation after action 1: You arrive at cabinet 1. On the cabinet 1, you see a bowl 1.
[assistant] ACTION: take bowl 1 from cabinet 1
[user]      Observation after action 2: You pick up the bowl 1 from the cabinet 1.
[assistant] ACTION: go to cabinet 4
[user]      Observation after action 3: You arrive at cabinet 4. ...
[assistant] ACTION: move bowl 1 to cabinet 4
[user]      Observation after action 4: You move the bowl 1 to the cabinet 4.

            Hint: Action 4 may contain an error.
            Valid actions now: take bowl 1 from cabinet 4; go to sinkbasin 1; ...
            Choose your next action.
```

## Setup differences from Part 1
The hint runs come from the earlier run `pilot4`, which used a **30-action** budget after the error
(Part 1 uses 50). To keep the comparison fair, the table below compares hint vs no hint within `pilot4`:
same 22 planted cases, same 30-action budget, one greedy run each.

## Results (22 planted cases, no hint → hint, 30-action budget)

| Metric | SFT | DPO | RLVR |
|---|---:|---:|---:|
| Task completion after error | 0 → 0 | 2 → 1 | 0 → 0 |
| – targeted / alternative | 0/0 → 0/0 | 0/2 → 1/0 | 0/0 → 0/0 |
| Original object repaired (incl. without success) | 1 → 2 | 1 → 5 | 3 → 7 |
| Misplaced object taken back out | 3 → 5 | 9 → 13 | 10 → 12 |
| Recognition without repair (heuristic) | 4 → 9 | 5 → 7 | 2 → 2 |
| Error carried forward | 17 → 11 | 14 → 10 | 17 → 13 |

Natural cases with the hint (4): no completions, 1 repair (DPO).

## Takeaways
1. **The hint raises repair at every stage, most for RLVR** (3 → 7 of 22, 32%), and fewer errors are
   carried forward.
2. **It does not raise completion**, which stays at 0–1/22 per checkpoint.
3. **Stages use the hint differently.** SFT mostly notices the error without acting on it (9/22
   recognition-only); RLVR mostly acts on it (7 repairs, 2 recognition-only); DPO is in between.
4. With the hint, DPO's only success is a targeted recovery; without it, both DPO successes used another object.

## Caveats and next steps
- Same caveats as Part 1, plus a shorter budget (30), which may cap completion.
- Recognition-only counts rely on the text heuristic.
- Still to run: wrong-location hints (does a wrong hint mislead?) and hints on clean tasks (false alarms),
  and the hint condition at the 50-action budget.

# Appendix

## Reproduce
```sh
.venv/bin/python alfworld_recovery/experiment.py cases --family clean   # also --family heat / cool
.venv/bin/python -m modal run alfworld_recovery/modal_alfworld.py --tag pilot4 --phases baseline,planted,planted_hint \
    --constrained --scaffold v3 --baseline-budget 50 --families clean,heat,cool
.venv/bin/python alfworld_recovery/experiment.py mine --tag pilot4
.venv/bin/python -m modal run alfworld_recovery/modal_alfworld.py --tag pilot4-b50 --phases planted,natural \
    --constrained --scaffold v3 --families clean,heat,cool --recovery-budget 50 --cases-tag pilot4
.venv/bin/python alfworld_recovery/experiment.py summarize --tag pilot4-b50
```
Tables and per-case outcomes: `tables.md`; per-run records: `runs.jsonl`; raw trajectories:
`artifacts/alfworld/runs/pilot4*/` (not in git). Code: branch `alfworld-error-recovery` (uncommitted).
