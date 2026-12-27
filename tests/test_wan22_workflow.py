import json
import tempfile
import unittest
from pathlib import Path

from reel_workflow import audio_mix, modal_video
from reel_workflow.clip_qa import inspect_clip
from reel_workflow.fiction import scenes as fiction_scenes
from reel_workflow.skills import load_skill_with_refs
from reel_workflow.wan_prompts import (
    OFFICIAL_NEG_PROMPT,
    compose_negative_prompt,
    detect_camera_moves,
    make_i2v_motion_prompt,
    validate_wan_prompt,
)


class Wan22WorkflowTests(unittest.TestCase):
    def test_wan22_skill_and_all_references_load(self) -> None:
        full = load_skill_with_refs("wan22")
        self.assertIn("Wan 2.2-A14B", full)
        self.assertIn("flow_shift", full)
        self.assertIn("LightX2V", full)
        self.assertIn("Practical-RIFE", full)
        self.assertIn("EXIF", full)

        subset = load_skill_with_refs("wan22", ["prompt-taxonomy", "render-params"])
        self.assertIn("Controlled Aesthetic Vocabulary", subset)
        self.assertIn(OFFICIAL_NEG_PROMPT[:12], subset)
        self.assertNotIn("LightX2V 4-step stiffness trap", subset)

    def test_validate_wan_prompt_rules(self) -> None:
        good_t2v = (
            "Night time, practical lighting, neon rim light, high contrast, medium wide shot, cool colors. "
            "Rain falls steadily across a narrow futuristic market alley filled with glowing food stalls and drifting steam vents. "
            "A hooded traveler walks slowly away from camera down wet asphalt reflecting pink and amber light as blurred pedestrians pass in the foreground. "
            "The camera tracks smoothly forward at shoulder height with steady parallax. "
            "Shallow depth of field, natural 35mm film grain, rich wet-surface reflections."
        )
        self.assertEqual(validate_wan_prompt(good_t2v, mode="t2v"), [])

        good_i2v = (
            "The camera performs a slow, smooth push-in toward the chilled glass bottle as fine droplets of condensation slide gradually down the curved surface. "
            "Cool mist curls softly across the dark slate tabletop behind it while a warm amber rim light sweeps gently along the glass edge."
        )
        self.assertEqual(validate_wan_prompt(good_i2v, mode="i2v"), [])

        # Double punctuation
        self.assertTrue(any("punctuation" in x.lower() for x in validate_wan_prompt("Slow push in on the rain.. Drops fall.", mode="i2v")))

        # Static character dump in I2V
        dump = "Jaya: 47yo South Asian conductor, charcoal jacket. The camera pushes in slowly as she nods."
        self.assertTrue(any("character-sheet" in x.lower() for x in validate_wan_prompt(dump, mode="i2v")))

        # Conflicting camera moves
        conflict = "The camera pans left while pushing in and pulling back slowly across the room."
        self.assertGreaterEqual(len(detect_camera_moves(conflict)), 2)
        self.assertTrue(any("competing camera" in x.lower() for x in validate_wan_prompt(conflict, mode="i2v")))

        # Mood fluff
        fluff = "She walks slowly. The frame is full of dynamism and vitality."
        self.assertTrue(any("mood fluff" in x.lower() for x in validate_wan_prompt(fluff, mode="i2v")))

        # Over 100 words in I2V
        too_long = ("The traveler walks slowly forward. " * 22).strip()
        self.assertTrue(any("100-word" in x for x in validate_wan_prompt(too_long, mode="i2v")))

    def test_compose_negative_prompt_keeps_official_baseline_and_dedups(self) -> None:
        neg = compose_negative_prompt("text, watermark, TEXT", "watermark, logo")
        self.assertTrue(neg.startswith(OFFICIAL_NEG_PROMPT))
        self.assertEqual(neg.lower().count("watermark"), 1)
        self.assertIn("logo", neg)

    def test_make_i2v_motion_prompt_avoids_duplication_and_double_periods(self) -> None:
        p = make_i2v_motion_prompt(
            "Conductor punches the ticket twice and nods.",
            "Close-up two-shot, subtle handheld push-in.",
        )
        self.assertNotIn("..", p)
        self.assertEqual(p.count("push-in"), 1)

    def test_fiction_scenes_outputs_dynamic_only_i2v_video_prompt(self) -> None:
        state = {
            "duration_seconds": 5,
            "story": {
                "title": "Station",
                "premise": "Two strangers share a bench.",
                "shots": [
                    {
                        "entity_ids": ["dev"],
                        "first_frame": "Dev stands on the rain-lit platform holding a blue tin.",
                        "action_and_end_frame": "Dev steps slowly under the glowing awning and exhales softly.",
                        "framing_and_camera": "Medium shot, slow push-in.",
                        "speaker_id": "",
                        "dialogue": "",
                    }
                ],
            },
            "creative_bible": {
                "genre": "drama",
                "tone": "quiet",
                "visual_style": "35mm naturalistic",
                "color_palette": "cool blue and warm amber",
                "lighting_arc": "night station",
                "continuity_mode": "multi_entity",
                "entities": [
                    {
                        "id": "dev",
                        "name": "Dev",
                        "kind": "person",
                        "locked_visual_tokens": "34yo South Asian man, navy jacket, light blue shirt",
                        "voice_id": "am_michael",
                    }
                ],
                "locations": ["train platform"],
            },
        }
        out = fiction_scenes(state)
        scene = out["scenes"]["scenes"][0]
        self.assertEqual(scene["mode"], "i2v")
        # Static sheet stays in image_prompt only.
        self.assertIn("34yo South Asian man", scene["image_prompt"])
        self.assertNotIn("34yo South Asian man", scene["video_prompt"])
        self.assertNotIn("..", scene["video_prompt"])
        self.assertEqual(scene["video_prompt"].count("slow push-in"), 1)
        self.assertTrue(scene["negative_prompt"].startswith(OFFICIAL_NEG_PROMPT))

    def test_modal_scenes_builder_t2v_and_raw_last_png_handoff(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            video_dir = out_dir / "video"
            video_dir.mkdir(parents=True)
            # Raw pre-encode PNG should be preferred over any MP4 extract (>100 bytes like a real PNG).
            (video_dir / "scene_01_last.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 200)
            (out_dir / "package.json").write_text(
                json.dumps(
                    {
                        "scenes": {
                            "scenes": [
                                {"number": 1, "mode": "t2v", "duration_seconds": 5.0, "video_prompt": "Rain falls steadily."},
                                {"number": 2, "mode": "i2v", "duration_seconds": 5.0, "video_prompt": "Walks forward.", "continuity_from_prev": True},
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )
            t2v_only = modal_video.build_modal_scenes(out_dir, mode="t2v", profile="a100_a14b", only_scene=1)
            self.assertEqual(t2v_only[0]["flow_shift"], 12.0)
            self.assertEqual(t2v_only[0]["guidance_scale"], 4.0)
            self.assertEqual(t2v_only[0]["guidance_scale_2"], 3.0)
            self.assertEqual(t2v_only[0]["num_inference_steps"], 40)

            cont = modal_video.build_modal_scenes(out_dir, mode="i2v", profile="a100_a14b", chain=True, only_scene=2)
            self.assertEqual(cont[0]["mode"], "i2v")
            self.assertTrue(cont[0]["drop_first_frame"])
            self.assertEqual(cont[0]["flow_shift"], 5.0)
            self.assertEqual(cont[0]["guidance_scale"], 3.5)
            self.assertEqual(cont[0]["guidance_scale_2"], 3.5)
            self.assertTrue(cont[0]["image_b64"])

    def test_ass_captions_scale_to_real_resolution(self) -> None:
        words = [{"word": "Midnight", "start": 0.0, "end": 0.5}, {"word": "rain.", "start": 0.5, "end": 1.0}]
        with tempfile.TemporaryDirectory() as tmp:
            p = audio_mix.write_ass_captions(words, Path(tmp) / "caps.ass", style="clean_sans", width=1408, height=2560)
            txt = p.read_text(encoding="utf-8")
            self.assertIn("PlayResX: 1408", txt)
            self.assertIn("PlayResY: 2560", txt)

    def test_clip_qa_rejects_missing_and_empty_clips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = inspect_clip(Path(tmp) / "nope.mp4")
            self.assertFalse(missing["ok"])
            empty = Path(tmp) / "empty.mp4"
            empty.write_bytes(b"")
            res = inspect_clip(empty)
            self.assertFalse(res["ok"])
            self.assertTrue(any("empty" in x.lower() for x in res["issues"]))

    def test_wan22_mcp_tools_work(self) -> None:
        from reel_workflow import wan22_mcp

        skill_text = wan22_mcp.wan22_get_skill("core")
        self.assertIn("Wan 2.2-A14B", skill_text)
        pf = json.loads(wan22_mcp.wan22_preflight_spec(mode="t2v", width=720, height=1280, num_frames=80))
        self.assertEqual(pf["width"], 704)
        self.assertEqual(pf["num_frames"], 77)
        self.assertEqual(pf["flow_shift"], 12.0)
        self.assertEqual(pf["guidance_scale_2"], 3.0)
        built = json.loads(wan22_mcp.wan22_build_i2v_prompt("The traveler walks slowly forward.", "Camera tracks smoothly forward."))
        self.assertTrue(built["ok"])


if __name__ == "__main__":
    unittest.main()
