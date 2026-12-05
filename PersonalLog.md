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

### Raw Notes (Thoughts)
- some of the angles might be impossible, especially the cameras behind the nets, the goals at the other end in very compressed, im curios to see how the model will behave or interpret stuff like that
- going to increase rec video clip from 15s to 20s or maybe 25s some of these goals require larger contexted for proper analysis, this is just a thought atm
- rather than refining model to differentiate between player, keep and ref, ill sort that during homography, based on color, position and etc to make this computationally cheaper and also to not waste resources and time on things not central to my project (liekly oging to be protytyping this way alot)
- decided on 11m, couldnt see much of a differnece, likely because clips short and minimal quality
- current issue, the ball isnt being detected (playing around with confidence level and image size, to see which best detects the ball without much noise, increasing size seems to work best but is roughly exponetial)
- deciding between bytetrack, ocsort and botsort > going with botsort because of its reinforcement learning based ReID (reidentification) which claims to help reidentity detected objects being blocked by others which would be crucial in soccer giving the angles
-changing from yolo11 to yolo26, i hear it works better as a modifiable pre trained model than yolo11 (great choice responds to training WAY better and while training the model takes slightly longer with 26 as pretrained, using the model is nearly 10 times faster, might even switch base model from 26m to 26l or 26xl, that has to be down stream thought, with augmentation trainign has doubled, which is a little hard to work around with, i plan to recuce it for speed, then when i get to a point where im training less rapidly, increase the augmentation, but this is currently proving to be inefficient progress wise, im spedning hours training for the improvement to be far too minute)
- did alot of data augmentation and while the player recognition has largely stabilized, the ball is only being rocgnized partially and ref and gk are finicky (although i may remove those classes, and differentiate them by shirt colour if it becomes a big issue so im not as worried about that)
- reclipped at the test clips i was using to test since i was using 360 and 720 videos, which i get uncertainty compounds when at low resolution on already large videos, i shoulve done this from the beginning player trakcing is alot better and ball is recognizd easier, definetely a stronger baseline, only issue is its taking nearly 4 times as long as it normally does to predict
- hand annotated 250 frames from similar angles (not from the same set i use to test) and added to data set pre training, before augementation to make ball detection better
- abandoning traingin yolopose to landmark est, every instance of the model is performing terribly, claudes diagnosis is: "The main problem is that Ultralytics threw away about two-thirds of your training data as "corrupt", and the notebook never shows you this."
- honestly behind scedule and since post detection is only a prerequisite to some of the more specified, therefore using PnLCalib
- or so i thought, ended up figuring out landmark model, pretty solid
- everything feels super fragmented so im going to draw a proposed pipeline and try and implement in that direction (use ai to generate diagram image)
- Todo, clean up code, didnt want to delete prev implementention, so everything bunched up rn and so many changes have been made,  doing ui can go last. Steps: clean code -> fixes some errors and bugs -> optimize, specifically fix jitteryness of homography is possible -> push pr + new pr -> start presentation prep and start saving images and frames -> start listing limitations -> start fault work on homography -> implement ui