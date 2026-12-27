import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from reel_workflow import fiction
from reel_workflow.offline import offline_critic
from reel_workflow.runner import iter_workflow
from reel_workflow.schemas import CreativeBible, EntitySheet
from reel_workflow.web import RunRequest
from reel_workflow.modal_video import build_modal_scenes


class FictionWorkflowTests(unittest.TestCase):
    def test_train_preset_reaches_review_with_24_timed_shots(self):
        request = RunRequest(
            planner="modal_fiction",
            workflow_name="Two-minute fiction test",
            topic="An original two-minute contemporary story set on an overnight sleeper train.",
            duration_seconds=120,
        )
        self.assertEqual(request.duration_seconds, 120)
        bible = CreativeBible(genre="romance", tone="quiet", visual_style="natural",
                              color_palette="amber", lighting_arc="dusk",
                              locations=["sleeper coach"], entities=[
                                  EntitySheet(id="mira", name="Mira", locked_visual_tokens="rust cardigan", voice_id="af_heart")])
        shot = fiction.ShotBeat(entity_ids=["mira"], first_frame="She holds the invitation.",
                                action_and_end_frame="She unfolds it.", framing_and_camera="Hand insert.")
        chunk_ok = [shot] * 4
        chunk_with_line = [shot, shot.model_copy(update={"speaker_id": "mira", "dialogue": "I saved you a seat."}),
                           shot.model_copy(update={"speaker_id": "mira", "dialogue": "None"}), shot]

        def fake_generate(schema, system, user, *, max_tokens=8000):
            name = schema.__name__
            if name == "FictionBible":
                return schema.model_validate(bible.model_dump())
            if name == "StoryChunk":
                js = schema.model_json_schema()
                self.assertEqual(js["properties"]["shots"]["minItems"], 4)
                self.assertEqual(js["properties"]["shots"]["maxItems"], 4)
                if "title" in schema.model_fields:
                    return schema.model_validate({"title": "Window", "premise": "A seat saved.",
                                                  "shots": [s.model_dump() for s in chunk_with_line]})
                return schema.model_validate({"shots": [s.model_dump() for s in chunk_ok]})
            return offline_critic()

        with tempfile.TemporaryDirectory() as tmp, patch("reel_workflow.runner.planner_session", nullcontext), patch.object(
            fiction, "generate", side_effect=fake_generate
        ), patch("reel_workflow.graph.structured", side_effect=AssertionError("Unexpected paid API")):
            state = dict(request.model_dump(), output_dir=tmp, generate_images=True)
            steps = dict(iter_workflow(state))
            self.assertFalse(steps["intake"]["generate_images"])
            self.assertEqual(steps["package"]["status"], "awaiting_review")
            scenes = steps["package"]["scenes"]["scenes"]
            self.assertEqual(len(scenes), 24)
            self.assertEqual(scenes[-1]["start_second"], 115)
            self.assertEqual(scenes[1]["speaker_id"], "mira")
            self.assertEqual(scenes[2]["voiceover"], "")
            self.assertEqual(scenes[2]["speaker_id"], "")
            # I2V separation: static wardrobe stays in image_prompt; video_prompt is dynamic-only.
            self.assertIn("rust cardigan", scenes[1]["image_prompt"])
            self.assertNotIn("rust cardigan", scenes[1]["video_prompt"])
            self.assertIn("unfolds", scenes[1]["video_prompt"].lower())
            pkg = Path(tmp) / "package.json"
            saved = json.loads(pkg.read_text())
            for row in saved["scenes"]["scenes"]:
                row.update(planned_duration_seconds=5, audio_duration_seconds=1.25)
            pkg.write_text(json.dumps(saved))
            frames = build_modal_scenes(Path(tmp), profile="l4_5b")
            self.assertEqual({x["num_frames"] for x in frames}, {81})

            with patch.object(fiction, "generate", side_effect=fiction.PlannerOutputLimit) as critic:
                resumed = dict(iter_workflow(steps["write_script"], start="script_critic"))
            self.assertEqual(critic.call_args.kwargs["max_tokens"], 768)
            self.assertEqual(resumed["package"]["status"], "needs_human")
            self.assertEqual(len(resumed["package"]["scenes"]["scenes"]), 24)
            self.assertFalse(resumed["package"]["scene_critic"]["approved"])

    def test_brief_requires_cast_and_preserves_gender_voices(self):
        self.assertEqual(fiction.FictionBible.model_json_schema()["properties"]["entities"]["minItems"], 1)
        payload = {
            "genre": "romance",
            "tone": "warm",
            "visual_style": "natural",
            "color_palette": "amber",
            "lighting_arc": "dusk",
            "entities": [
                {"id": "Mira Lead", "name": "Mira", "kind": "person", "locked_visual_tokens": "rust cardigan", "voice_id": "af_heart"},
                {"id": "Leela", "name": "Leela", "kind": "person", "locked_visual_tokens": "sage shawl", "voice_id": "af_heart"},
                {"id": "Blue Tin", "name": "Cake Tin", "kind": "object", "locked_visual_tokens": "dented blue tin", "voice_id": "bm_george"},
            ],
            "locations": ["sleeper coach"],
        }
        with patch.object(fiction, "generate", return_value=fiction.FictionBible.model_validate(payload)):
            out = fiction.brief({"topic": "Test", "duration_seconds": 120, "avoid": "logos"}, "")
        entities = out["creative_bible"]["entities"]
        self.assertEqual(entities[0]["id"], "mira_lead")
        self.assertEqual(entities[0]["voice_id"], "af_heart")
        self.assertTrue(entities[1]["voice_id"].startswith(("af_", "bf_")))
        self.assertNotEqual(entities[0]["voice_id"], entities[1]["voice_id"])
        self.assertEqual(entities[2]["voice_id"], "")
        self.assertEqual(out["creative_bible"]["continuity_mode"], "multi_entity")
        self.assertIn("logos", out["creative_bible"]["negative_prompt"])

    def test_chunk_schema_constrains_ids_and_clean_dialogue(self):
        schema = fiction._chunk_schema(4, ["mira", "dev", "tin"], ["mira", "dev"], include_header=True)
        js = schema.model_json_schema()
        beat = js["$defs"]["ConstrainedShotBeat"]
        self.assertEqual(beat["properties"]["entity_ids"]["items"]["enum"], ["mira", "dev", "tin"])
        self.assertEqual(beat["properties"]["speaker_id"]["enum"], ["", "mira", "dev"])
        self.assertEqual(fiction._clean_dialogue("None"), ("", ""))
        self.assertEqual(fiction._clean_dialogue("[]"), ("", ""))
        self.assertEqual(fiction._clean_dialogue("[silence]"), ("", ""))
        self.assertEqual(fiction._clean_dialogue("“You kept it?”"), ("You kept it?", ""))
        self.assertEqual(
            fiction._clean_dialogue("['Mira: I wanted you at the opening.']", {"mira": "mira"}),
            ("I wanted you at the opening.", "mira"),
        )
        self.assertEqual(
            fiction._clean_dialogue("Dev: 'Depends if she lets me sit down.'", {"dev": "dev"}),
            ("Depends if she lets me sit down.", "dev"),
        )
        sample = "Premise line.\n\n0–20s. First block.\n\n20–40s. Second block.\n\n40–60s. Third block."
        sliced = fiction._slice_timed_section(sample, 20, 40)
        self.assertIn("Premise line.", sliced)
        self.assertIn("Second block.", sliced)
        self.assertNotIn("First block.", sliced)
        self.assertNotIn("Third block.", sliced)


    def test_review_is_tied_to_the_rendered_take(self):
        from reel_workflow import web
        with tempfile.TemporaryDirectory() as tmp, patch.object(web, "ROOT", Path(tmp)), patch.object(
            web, "_guard", return_value=("viewer", None)
        ):
            root = Path(tmp) / "output" / "test-film"
            (root / "video").mkdir(parents=True)
            clip = root / "video/scene_01.mp4"
            clip.write_bytes(b"first take")
            payload = web.ClipReview(take=web._take_version(clip), decision="revise", note="00:02 Keep the tin in her left hand.")
            self.assertEqual(web.review_clip("test-film", 1, payload, None)["decision"], "revise")
            clip.write_bytes(b"second take")
            self.assertEqual(web.review_clip("test-film", 1, payload, None).status_code, 409)
            self.assertEqual(len(list((root / "reviews").glob("*.json"))), 1)

    def test_cast_audio_keeps_silent_and_spoken_shot_lengths(self):
        import numpy as np
        import soundfile as sf
        from reel_workflow import audio_mix
        with tempfile.TemporaryDirectory() as tmp, patch("kokoro_onnx.Kokoro") as kokoro, patch.object(
            audio_mix, "ensure_kokoro_models", return_value=("model", "voices")
        ), patch.object(audio_mix, "transcribe_words", return_value=[]):
            root = Path(tmp)
            pkg = {"planner": "modal_fiction", "creative_bible": {"entities": [{"id": "a", "voice_id": "af_heart"}]},
                   "scenes": {"scenes": [{"number": 1, "duration_seconds": 5, "voiceover": ""},
                                          {"number": 2, "duration_seconds": 5, "voiceover": "Yes.", "speaker_id": "a"}]}}
            (root / "package.json").write_text(json.dumps(pkg))
            kokoro.return_value.create.return_value = (np.ones(24000, dtype=np.float32) * .01, 24000)
            for _ in range(2):
                audio_mix.synthesize_voiceover(root)
            self.assertEqual(kokoro.return_value.create.call_args.kwargs["voice"], "af_heart")
            self.assertEqual(sf.info(root / "audio/voiceover.wav").duration, 10)
            scenes = json.loads((root / "scenes.json").read_text())["scenes"]
            self.assertEqual(scenes[1]["audio_duration_seconds"], 1)
            self.assertEqual(scenes[1]["start_second"], 5)
