---
name: visual-prompts
description: Write 9:16 image prompts for Shorts scenes, and generate a still only when a scene needs a reference frame.
---

# Visual prompts

Each scene gets one image prompt for a vertical 9:16 still.

## Prompt rules

- Describe subject, action, setting, lighting, and camera distance.
- Build the matching video prompt in this order: shot type and one camera move, subject and one action, setting, lighting and style, then what stays out of frame.
- Repeat the same look in every scene prompt.
- No logos, no celebrity likenesses, no unreadable tiny text.
- Keep the look consistent across scenes: same palette and same world.
- On-screen text is added later. Do not ask the image model to render paragraphs.

## When to generate a still

Generate a still when the scene needs a reference frame for the later video step, or when the visual is hard to judge from text alone. Skip generation when the prompt is enough for review.
