# Wan 2.2 Prompt Taxonomy & Empirical Patterns

Grounded in Alibaba's official `Wan-Video/Wan2.2/wan/utils/system_prompt.py` and empirical analysis of all **94 videos** on `wan-22.toolbomber.com` (prompt lengths: min 20w, **median 101w**, avg 96.8w, max 181w).

## 1. Controlled Aesthetic Vocabulary (`T2V-A14B`)

Choose **at most 4** tags when they genuinely serve the shot (leave out any tag that conflicts with the scene or motion):

- **Time of day:** `day time`, `night time`, `dawn time`, `sunrise time`, `dusk time`, `sunset time` *(default `day time` if unspecified and outdoor)*
- **Light source:** `daylight`, `artificial lighting`, `moonlight`, `practical lighting`, `firelight`, `fluorescent lighting`, `overcast lighting`, `sunny lighting`
- **Light quality / intensity:** `soft lighting`, `hard lighting`
- **Light angle:** `top lighting`, `side lighting`, `underlighting`, `edge lighting`, `rim lighting`, `silhouette lighting`
- **Contrast / saturation:** `low contrast`, `high contrast`, `saturated colors`, `desaturated colors`
- **Color tone:** `warm colors`, `cool colors`, `mixed colors`
- **Shot size:** `extreme close-up shot`, `close-up shot`, `medium close-up shot`, `medium shot`, `medium wide shot`, `wide shot`, `extreme wide shot`
- **Angle *(omit if describing camera movement)*:** `eye-level shot`, `over-the-shoulder shot`, `low angle shot`, `high angle shot`, `dutch angle shot`, `aerial shot`, `overhead shot`
- **Composition:** `center composition`, `balanced composition`, `left-heavy composition`, `right-heavy composition`, `symmetrical composition`, `short-side composition`
- **Shot count:** `clean single shot`, `two shot`, `three shot`, `group shot`, `establishing shot`
- **Lens feel:** `medium lens`, `wide-angle lens`, `long-focus lens`, `telephoto lens`, `fisheye lens`

## 2. Stylization Rule

For **non-live-action** styles (`stop-motion claymation`, `2D thick painting anime`, `watercolor painting`, `3D origami`, `felt style`, `pixel art`, `puppet animation`, `tilt-shift photography`):
- Put the **style tag FIRST**.
- **Do NOT** inject live-action cinema lighting tags that fight the illustrated medium.

## 3. T2V-A14B Structure (60–200 words, target 80–120 words)

1. Up to 4 aesthetic tags (or style tag first for non-realistic media).
2. Subject (visible traits, clothing, age, expression, posture) + concrete setting & background depth.
3. Explicit physical action progression (beginning → unfolding) with speed/amplitude modifiers (`slowly`, `gradually`, `smoothly`, `steadily`, `explosively`).
4. Ambient secondary motion (drifting steam, wind in grass, flickering oil lamps, blurred passersby).
5. **One** dominant camera move written as a plain sentence (`The camera tracks smoothly forward at shoulder height with steady parallax.`).
6. Grounded finish texture (`35mm film grain`, `shallow depth of field`, `natural shadows`). No empty fluff.

### Validated T2V Example (~87 words)
> `Night time, practical lighting, neon rim light, high contrast, medium wide shot, cool colors. Rain falls steadily across a narrow futuristic market alley filled with glowing food stalls and drifting steam vents. A hooded traveler walks slowly away from camera down wet asphalt reflecting pink and amber light as blurred pedestrians pass in the foreground. The camera tracks smoothly forward at shoulder height with steady parallax. Shallow depth of field, natural 35mm film grain, rich wet-surface reflections.`

*(Note: when blue/daylight sky is visible, describe clear vivid blue sky to avoid sky blowout/overexposure.)*

## 4. I2V-A14B Structure (≤100 words, Dynamic-Only)

**Rule from official `I2V_A14B_EN_SYS_PROMPT`:** Remove static descriptions already visible in the input image. Spend 100% of tokens on:
1. **Primary subject motion** (direction + speed + body part/expression change).
2. **One dominant camera move** (`The camera pushes in slowly...`, `Fixed camera.`).
3. **Environmental / secondary motion** (hair, fabric, steam, water ripples, blurred background movement).
4. **Optional preservation cue** when identity/product matters (`Keep the face/bottle label unchanged while mist and light drift smoothly.`).

### Validated I2V Example (~63 words)
> `The camera performs a slow, smooth push-in toward the chilled glass bottle as fine droplets of condensation slide gradually down the curved surface. Cool mist curls softly across the dark slate tabletop behind it while a warm amber rim light sweeps gently along the glass edge, catching floating dust motes in shallow depth of field. Natural commercial pacing, steady locked horizon.`

## 5. Forbidden Patterns (What Degrades Wan 2.2)

- Duplicated camera/shot lines or stray punctuation (`..`).
- Verbatim character-sheet/wardrobe dumps pasted into `i2v` prompts.
- Multiple competing actions stacked in one 5s shot (`runs, waves, jumps, and turns around`).
- Compound conflicting camera moves (`dolly back while orbiting right and tilting up`) — frequently ignored.
- Literary mood commentary (`evokes a sense of poetic dynamism and formal tension`).
- Requesting readable paragraphs, logos, or exact brand typography inside generated video frames.

## 6. Upstream Note

Alibaba's raw `system_prompt.py` also contains content-substitution rules (#8–#10) that silently replace sensitive prompts with unrelated scenes. Those rules are intentionally omitted from this reusable skill; content policy belongs in the caller's application layer.
