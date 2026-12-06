# Personal Log:
*Last Entry:* 2026-11-11

## Milestone Presentation Feedback

- **Reduce scope, but define the solution more clearly**
  - Better: a smaller scope with a well-defined solution
  - Worse: a large scope with loose, vague definitions
- **"Defense" needs a precise definition**
  - Defenders aren't the only ones involved in defending
  - Need to decide which of these I'm actually analyzing:
    - the defender players only
    - all players who are defending (any position)
    - the whole pitch (team-wide defensive shape)
  - Then define everything else (metrics, outputs, evaluation) accordingly
- **Don't be too attached to the current plan/methods**
  - Need to try things, prototype, and adapt/adjust based on what happens
- **The homography is the real weight of this project**
  - Camera perspective → field perspective mapping is the core technical challenge
  - Most of the effort should go here

#### <u>Main Takeaways</u>

  - Lock down the definition of "defense" (defenders / defending players / whole pitch) before building more
  - Narrow the scope and write the solution up concretely
  - Stay flexible: adjust the method based on what the prototype shows

## Homography 

#### <u>Original Approach</u>

- Initially discussed with the prof: use the **lawn (mowing) stripes** to compute the camera → field homography
- Prototyped on ~10 videos, deliberately varied:
  - horizontal vs. vertical angles (bench-to-bench vs. post-to-post)
  - different ranges: some cover the whole field, others only half
  - panning cameras

#### <u>Lawn Stripes Aren't Gon Work :C</u>

- **Stripe count and width differ from field to field**
  - roughly 9–12 m wide, from my research
  - no consistent number of stripes to rely on
  - sometimes strips are horizontal, sometimes their vertical
  - especially a problem because my data is so varied in angle and range
- **Stripes are identical to each other, with no numbering**
  - unless the whole field is visible at once, there's no way to tell which stripe is which
  - e.g. if I see 7 stripes, I can't know which one is the leftmost/rightmost → uninterpretable
- **Panning makes it a no-go**
  - stripes would only work if the whole field were visible all the time
  - that isn't the case with panning cameras

#### <u>New Approach</u>

- **Use the white paint pitch markings instead of lawn stripes**
  - should be able to achieve a similar result
  - markings are distinguishable and have meaning (unlike identical stripes)
- **Use ratios instead of absolute coordinates**
  - originally: compute coordinates from a fixed field size
  - problem: field size isn't as consistent between games as I thought
  - now: infer ratios from the white pitch markings themselves

## Detection & Tracking

#### <u>Data & Clips</u>

- **Some camera angles might be impossible**
  - especially cameras behind the nets, where the far goal gets very compressed
  - curious to see how the model handles them
- **Thinking of making clips longer (15s → 20 or 25s)**
  - some goals need more build-up to judge properly
  - just an idea for now
- **Re-clipped my test videos**
  - I'd been using 360p and 720p footage, which was a mistake from the start
  - errors pile up at low resolution, especially on already large videos
  - tracking is much better and the ball is easier to find, so a stronger baseline
  - downside: predictions now take about 4x as long

#### <u>Model Choices</u>

- **Started on YOLO11 (medium)**
  - couldn't see much difference between sizes, likely because my clips are short and low quality
- **Moved to YOLO26**
  - trains noticeably better as a starting point
  - training takes a bit longer, but running it is about 10x faster
  - might try a bigger version later
- **Tracker: BoT-SORT** (over ByteTrack and OC-SORT)
  - better at recognizing a player again after someone blocks them
  - that will happen constantly in soccer
- **Not teaching the model to separate players, keepers, and refs**
  - I'll sort that out later using shirt colour and position
  - cheaper, and keeps me on the parts that matter
  - I'll probably prototype this way a lot

#### <u>The Ball Problem</u>

- **The ball wasn't being picked up**
  - bigger input images helped most, but the cost grows fast
- **Added 250 hand-labelled frames**
  - from similar angles, kept separate from my test clips
  - plus a lot of augmentation
- **Where it stands**
  - players are mostly stable
  - ball is only partly there
  - keeper/ref are finicky (can drop them and use shirt colour if it gets bad)
- **Augmentation doubled training time for tiny gains**
  - cutting it back for now
  - will turn it up later once progress slows down

## Homography Update

- **Pose-style landmark training kept failing**
  - a huge chunk of the training data was silently thrown out as "corrupt"
  - I never saw it happen
- **Honestly behind schedule**
  - reached for PnLCalib, a ready-made calibration tool
  - then ended up getting my own landmark model working after all
  - it's pretty solid
- **Still open:** the homography is jittery, so I'll try to smooth it

## Metrics, Faults & Overlay

#### <u>Metrics</u>

- **Filled in the metrics (they were just empty stubs)**
  - back line = whoever's closest to the deepest defender
  - from that I get gaps, depth, how far the line lags the ball, who's goal-side, and how tight the pressure is
  - all in real pitch metres

#### <u>Faults</u>

- **All five faults from the proposal are in**
  - using the starting thresholds from the README
  - they have to hold for a bit, not just flicker for a frame
  - only the last 5 seconds before the shot are checked
  - that decides breakdown or breakthrough
- **Added an "inconclusive" label**
  - for when tracking is too thin (under about 40% usable)
  - I'd rather say "can't tell" than let bad tracking pass as a real verdict

#### <u>Overlay</u>

- **Done:** radii, lines between defenders (turn red when the gap is too big), and a ring on the ball
  - drawn in pitch space, then projected back onto the video
  - so it lines up with the board

## App & Infrastructure

- **One call runs everything**
  - takes a clip and returns the videos, metrics, label, and evidence
  - the UI only ever reads from that
- **Simple web app**
  - upload a clip → annotated video, tactical board, time series, conclusion with a full breakdown
  - there's an AI coach tab, but it's only a stub for now
- **Fake demo**
  - scripted positions so the app works without the model or a real clip
  - clearly labeled as fake in the UI
- **Boring fixes**
  - paths no longer break depending on where I run things
  - cleaned up a doubled requirements file
  - re-encoded videos so browsers can play them

## Smoothening Out

- **Smoothed out the jitter**
  - tightened pitch-point checks so bad detections don't slip through—now requiring at least 5 points and a solid match rate instead of trusting any 4, which used to let swapped or mixed-up points sneak in
  - added a sanity check across neighboring frames to toss out sudden camera jumps—a fixed point's biggest jump dropped from 7.71m down to a smooth 2.00m on a test clip with a bad frame
  - filled in missing frames from neighbors, widened smoothing to 7 frames, and bundled all the steps under one main function used across the pipeline
- **Fault window & reporting updates**
  - widened the fault check window from 5s to 7s before the shot (using the full clip if it's shorter), while keeping all the on-screen tactical visuals running across the whole video
  - fixed a reporting bug so the log shows the real time span checked alongside the requested window on short clips

#### <u>Main Takeaways</u>

  - Detection and tracking are much better since moving to higher-res clips and YOLO26; the ball is the weak spot
  - Landmark-based homography is working, but jittery
  - Metrics, faults, overlay, and app are built, but only proven on the fake demo, not a real goal
  - Next: clean up, fix, smooth, then start the fault work for real