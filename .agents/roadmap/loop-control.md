<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Copyright (c) 2026 Martin Schröder <info@swedishembedded.com> -->

# Loop control: observable and controllable learning loops

Scope: treating a generational learning loop as a control system: its state measured at every generation from the run's records (`splinter observe`), every recipe knob declared with the state variable it is meant to move and proven to move it (`splinter probe`), and what each measured knob did.

## Status

A loop is observable when its output alone says why a generation did or did
not improve, and controllable when every knob names the state variable it
moves and a probe shows that it does. Built: `splinter observe RUN...`
(`splinter_factory::observe`, SDK `splinter_sdk::factory::observe`) reading
data, training, capability, conduct and system variables per generation from
the committed products; the recipe `knobs:` section
(`splinter_factory::knobs`, checked at compile) and `splinter probe RUN
--knob NAME=VALUE --out DIR`, tested with the fake worker and trainer.

## Measured

| Knob | Moves | Measured |
|---|---|---|
| `model.train` `params.epochs` | `training.epochs_at_selected` | 4B generation 2 retrained from 0.97 to 1.89 epochs at the selected step: the budget moved, capability did not follow (knowledge 246) |

## Finish for release

- [ ] Supervised tokens per record in `composition.json` (one `measure` call
  per dataset through the trainer seam; records hold characters today).
- [ ] A `--slice` option on `splinter probe` that narrows the forked recipe's
  tasks and budget, so any run is probeable cheaply.

## Needs a GPU run or hardware

- A probe on a real run; repeated probes with seeds and an interval before
  `did not move` counts as a defect for a stochastic variable.

## Not started (outside this release)

- The four undecided failure classes and unverified successes need a tool
  effect contract in sven (which calls write and which read) and the final
  state against the agent's account; the repeat rule needs an error status per
  call in the trajectory.
- A frontier rule and difficulty steering as recipe parameters, so they can be
  declared as knobs; measuring `replay_share` and the teacher's share.
