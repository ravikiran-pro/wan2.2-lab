---
name: scene-breakdown
description: Break an approved Shorts script into timed vertical scenes.
---

# Scene breakdown

Turn the spoken script into scenes a later video step can shoot.

## Rules

- Match Wan 2.2-A14B's native ~5s shot cadence: 15s → 3 scenes, 20s → 4 scenes, 30s → 6 scenes, 45s → 9 scenes, 60s → 12 scenes, 120s → 24 scenes.
- Each scene lasts about 4 to 5 seconds (native `81f @ 16fps ≈ 5.06s`), and never more than 15 seconds.
- Keep each 5-second scene's voiceover concise (roughly 7–11 words; max 13) so narration lands cleanly inside its shot without spilling across cuts.
- Route recurring named characters, locked props/wardrobe, and multi-shot narrative continuity to `mode="i2v"` so keyframes anchor identity across cuts; reserve `mode="t2v"` for standalone environments or one-off anonymous shots.
- Scene durations must add up to the target length, within 2 seconds.
- Every scene needs: voiceover, on-screen text of 3 to 6 words, shot type, what the viewer sees, and one video prompt.
- Follow the shot-brief skill for that video prompt: one action, one camera move, and the same look in every scene.
- The first frame must show the hook visually.
- Prefer close-ups. Keep text away from the bottom and right edges.
- Visuals should show a second beat the voiceover does not spell out.
