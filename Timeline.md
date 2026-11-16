# Timeline

> **CURRENTLY: Oct 25, end of Week 3 (~27% through).**
> Should have: setup done, clips chosen, detection and tracking started, rough homography on one clip. Metrics start ~Oct 28.

## Milestones (Intial)

| Week | Dates | Milestone | PR branch |
|---|---|---|---|
| 1-2 | Oct 8-21 | Setup, literature review, clips chosen | `pipeline/setup` |
| 3-4 | Oct 22-Nov 4 | Video to pitch coordinates | `pipeline/video-to-positions` |
| 4-5 | Oct 29-Nov 11 | Metrics and overlay | `pipeline/metrics-overlay` |
| 5-6 | Nov 5-18 | Fault rules and labeling | `pipeline/faults-labeling` |
| 6-7 | Nov 12-25 | Evaluation | `pipeline/evaluation` |
| 7-8 | Nov 19-Dec 2 | Report and demo | `pipeline/final` |

## Milestones (Adjusted)

| Phase | Dates | Milestone | PR branch |
|---|---|---|---|
| 1 | Oct 08-Oct 25 | Setup, literature review, clips chosen | `pipeline/setup` |
| 2 | Oct 26-Nov 18 | Video to pitch coordinates | `pipeline/video-to-positions` |
| 3 | Oct 17-Nov 23 | Metrics and overlay | `pipeline/metrics-overlay` |
| 4 | Nov 21-Nov 27 | Fault rules and labeling | `pipeline/faults-labeling` |
| 5 | Nov 26-Dec 01 | Evaluation | `pipeline/evaluation` |
| 6 | Nov 30-Dec 04 | Report and demo (Rough Draft) | `pipeline/final` |
| 7 | Dec 04-Dec 14 | Final paper and presentation | `N/A` |

One PR per milestone, merged to `main` when the milestone's output exists.

## To-do

**Setup** [Completed]
- [x] Repo and environment working
- [x] Data access confirmed
- [x] 5-10 goal clips chosen
- [x] Literature review notes

**Video to positions** [Current]
- [x] Object detection 
  - [x] Player and Ball
  - [ ] Pitch Landmarks
- [ ] Model fine-tuning (IP - working, just badly)
- [ ] Tracking (IP)
- [ ] Team assignment
- [ ] Field calibration
- [ ] Homography
- [ ] *Output: one clip as `frame, id, team, x, y`*

**Metrics and overlay**
- [ ] Defensive radius and line metrics
- [ ] Overlay on video
- [ ] Concurrent Tactical Board play by play
- [ ] *Output: one annotated clip (main demo visual)*

**Faults and labeling** [Goal]
- [ ] Fault rules and labels
  - [ ] Tweak Definitions (particularly defender players vs players defending)
- [ ] Hand-label validation set
- [ ] End-to-end run on all clips
- [ ] *Output: label and triggering faults per clip*

**Evaluation**
- [ ] Agreement with hand labels
- [ ] Threshold sensitivity
- [ ] Perception error
- [ ] *Output: results table*

**Final**
- [ ] Error analysis
- [ ] README and demo assets
- [ ] Report and slides
