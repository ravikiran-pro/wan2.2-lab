import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reel_workflow.env import load_env
from reel_workflow.graph import run_workflow
from reel_workflow.offline import offline_script
from reel_workflow.package import write_package
from reel_workflow.policy import deterministic_scene_issues, deterministic_script_issues, script_text
from reel_workflow.schemas import ScenePack, ScriptDraft
from reel_workflow.timing import word_budget


class ReelWorkflowTests(unittest.TestCase):
    def test_dotenv_sets_missing_key_and_keeps_existing_value(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("XAI_API_KEY=from-dotenv\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("XAI_API_KEY", None)
                load_env(env_path)
                self.assertEqual(os.environ.get("XAI_API_KEY"), "from-dotenv")
                os.environ["XAI_API_KEY"] = "already-set"
                load_env(env_path)
                self.assertEqual(os.environ.get("XAI_API_KEY"), "already-set")

    def test_studio_input_schema_asks_for_a_topic(self) -> None:
        from reel_workflow.graph import graph

        schema = graph.get_input_jsonschema()
        self.assertIn("topic", schema.get("properties", {}))
        self.assertIn("duration_seconds", schema.get("properties", {}))

    def test_word_budget_scales_with_duration(self) -> None:
        self.assertEqual(word_budget(30), 72)
        self.assertGreater(word_budget(45), word_budget(30))

    def test_offline_workflow_reaches_scene_review(self) -> None:
        state = run_workflow(
            topic="why airport coffee costs more",
            duration_seconds=40,
            offline_mode=True,
        )
        self.assertEqual(state["status"], "awaiting_review")
        script = ScriptDraft.model_validate(state["script"])
        self.assertEqual(script.lines[0].role, "hook")
        self.assertTrue(state["scenes"]["scenes"])
        self.assertTrue(state["script_critic"]["approved"])
        self.assertTrue(state["scene_critic"]["approved"])

    def test_package_writes_script_and_scenes(self) -> None:
        state = run_workflow("faceless shorts originality", duration_seconds=30, offline_mode=True)
        self.assertEqual(state["status"], "awaiting_review")
        with tempfile.TemporaryDirectory() as tmp:
            root = write_package(state, Path(tmp) / "pack")
            self.assertTrue((root / "script.md").exists())
            self.assertTrue((root / "scenes.md").exists())
            payload = json.loads((root / "package.json").read_text())
            self.assertEqual(payload["status"], "awaiting_review")
            self.assertIn("Video generation is not part of this package.", payload["next_step"])

    def test_offline_lengths_stay_inside_review_limits(self) -> None:
        topics = (
            "why airport coffee costs more",
            "why a very long topic about airport coffee prices and terminal leases still needs one clear mechanism",
        )
        for topic in topics:
            for seconds in (15, 30, 40, 45, 60):
                state = run_workflow(topic, duration_seconds=seconds, offline_mode=True)
                self.assertEqual(state["status"], "awaiting_review", state.get("script_critic"))
                script = ScriptDraft.model_validate(state["script"])
                scenes = ScenePack.model_validate(state["scenes"])
                self.assertEqual(deterministic_script_issues(script, seconds), [])
                self.assertEqual(deterministic_scene_issues(scenes, seconds), [])
                spoken = " ".join(scene.voiceover for scene in scenes.scenes)
                self.assertEqual(spoken, script_text(script))

    def test_offline_script_keeps_payoff_for_short_targets(self) -> None:
        script = offline_script("faceless shorts originality", 15)
        self.assertEqual(script.lines[0].role, "hook")
        self.assertEqual(script.lines[-1].role, "payoff")

    def test_published_public_visitor_can_start_a_run(self) -> None:
        from fastapi.testclient import TestClient

        from reel_workflow import web

        web._active_run = False
        web._run_times.clear()
        web._global_runs.clear()
        with patch.dict(os.environ, {"CURSOR_APP_ID": "app_test"}, clear=False):
            with patch.object(web, "_identity", return_value={"verified": False, "reason": "missing_header"}):
                with patch.object(web, "iter_workflow", return_value=iter(())):
                    client = TestClient(web.app)
                    response = client.post(
                        "/api/runs",
                        json={"topic": "airport coffee", "duration_seconds": 15, "generate_images": False},
                        headers={"Sec-Fetch-Site": "same-origin"},
                    )
        self.assertEqual(response.status_code, 200)
        self.assertIn("shorts_visitor=", response.headers.get("set-cookie", ""))
        self.assertNotIn("Sign in to run the workflow.", response.text)

    def test_a_video_prompt_longer_than_180_characters_can_start(self) -> None:
        from fastapi.testclient import TestClient

        from reel_workflow import web

        prompt = (
            "Medium close-up, warm practical light, vertical 9:16, centered subject. "
            "A traveler’s hand holds a plain kraft coffee cup above a worn airport counter, "
            "and one pale floor tile sits directly under the cup. The hand slowly lowers the cup "
            "until it hovers just above that single square, then holds still. Warm light slowly "
            "drifts across the tile edge while distant travelers pass as soft blurred shapes. "
            "The camera slowly pushes in, keeping the cup in the middle third and the lower third clear. "
            "One continuous shot, no cut, no readable text, no logo."
        )
        self.assertGreater(len(prompt), 180)
        self.assertLessEqual(len(prompt), 2000)
        web._active_run = False
        web._run_times.clear()
        web._global_runs.clear()
        with patch.dict(os.environ, {"CURSOR_APP_ID": "app_test"}, clear=False):
            with patch.object(web, "_identity", return_value={"verified": False, "reason": "missing_header"}):
                with patch.object(web, "iter_workflow", return_value=iter(())):
                    client = TestClient(web.app)
                    accepted = client.post(
                        "/api/runs",
                        json={"topic": prompt, "duration_seconds": 15, "generate_images": False},
                        headers={"Sec-Fetch-Site": "same-origin"},
                    )
                    too_long = client.post(
                        "/api/runs",
                        json={"topic": "x" * 8001, "duration_seconds": 15, "generate_images": False},
                        headers={"Sec-Fetch-Site": "same-origin"},
                    )
        self.assertEqual(accepted.status_code, 200)
        self.assertEqual(too_long.status_code, 422)
        self.assertEqual(too_long.json()["error"], "Keep the topic under 8000 characters.")

    def test_a_run_without_a_browser_origin_is_refused(self) -> None:
        from fastapi.testclient import TestClient

        from reel_workflow import web

        client = TestClient(web.app)
        response = client.post(
            "/api/runs",
            json={"topic": "airport coffee", "duration_seconds": 15, "generate_images": False},
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.json()["error"], "Cross-site requests are refused.")

    def test_public_run_state_hides_server_paths(self) -> None:
        from reel_workflow.web import _public_state

        public = _public_state(
            {
                "output_dir": "/tmp/secret-host/output/airport-coffee",
                "errors": ["Scene 1 still failed: /tmp/secret-host/output/airport-coffee/stills/scene-01.png"],
                "scenes": {
                    "scenes": [
                        {"number": 1, "still_path": "/tmp/secret-host/output/airport-coffee/stills/scene-01.png"}
                    ]
                },
            }
        )
        self.assertEqual(public["output_dir"], "output/airport-coffee")
        self.assertEqual(public["errors"], ["Scene 1 still failed."])
        self.assertEqual(public["scenes"]["scenes"][0]["still_path"], "scene-01.png")
        self.assertNotIn("/tmp/secret-host", json.dumps(public))

    def test_local_run_still_needs_the_simulated_viewer(self) -> None:
        from fastapi.testclient import TestClient

        from reel_workflow import web

        env = {key: value for key, value in os.environ.items() if key not in {"CURSOR_APP_ID", "VERCEL"}}
        with patch.dict(os.environ, env, clear=True):
            with patch.object(web, "_identity", return_value={"verified": False, "reason": "missing_header"}):
                client = TestClient(web.app)
                response = client.post(
                    "/api/runs",
                    json={"topic": "airport coffee", "duration_seconds": 15, "generate_images": False},
                    headers={"Sec-Fetch-Site": "same-origin"},
                )
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["error"], "Sign in to run the workflow.")

    def test_upstream_skills_load_for_the_matching_steps(self) -> None:
        from reel_workflow.skills import load_upstream, skill_prompt

        script_prompt = skill_prompt(
            load_upstream("youtube-shorts"),
            load_upstream("faceless-shorts-script"),
        )
        self.assertIn("three hooks", script_prompt.lower())
        self.assertIn("8 words or fewer", script_prompt)
        self.assertIn("requested duration and word budget", script_prompt)
        critic_prompt = skill_prompt(
            load_upstream("script-evaluator"),
            load_upstream("pre-publish-gate"),
            load_upstream("shorts-policy-check"),
            load_upstream("fact-check"),
        )
        self.assertIn("HOOK STRENGTH", critic_prompt)
        self.assertIn("swipe test", critic_prompt.lower())
        self.assertIn("Reused content", critic_prompt)
        self.assertIn("Supported", critic_prompt)

    def test_still_endpoint_serves_valid_png_and_blocks_traversal(self) -> None:
        from fastapi.testclient import TestClient

        from reel_workflow import web

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stills_dir = root / "output" / "test-slug" / "stills"
            stills_dir.mkdir(parents=True)
            img = stills_dir / "scene-01.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
            jpg = stills_dir / "scene-02.png"
            jpg.write_bytes(b"\xff\xd8\xff\xe0fakejpeg")
            with patch.object(web, "ROOT", root):
                client = TestClient(web.app)
                ok = client.get(
                    "/api/output/test-slug/stills/scene-01.png",
                    headers={"Sec-Fetch-Site": "same-origin"},
                )
                ok_jpg = client.get(
                    "/api/output/test-slug/stills/scene-02.png",
                    headers={"Sec-Fetch-Site": "same-origin"},
                )
                bad_name = client.get(
                    "/api/output/test-slug/stills/secret.txt",
                    headers={"Sec-Fetch-Site": "same-origin"},
                )
                bad_slug = client.get(
                    "/api/output/..%2Fetc/stills/scene-01.png",
                    headers={"Sec-Fetch-Site": "same-origin"},
                )
                cross_site = client.get("/api/output/test-slug/stills/scene-01.png")
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.headers["content-type"], "image/png")
        self.assertEqual(ok_jpg.status_code, 200)
        self.assertEqual(ok_jpg.headers["content-type"], "image/jpeg")
        self.assertEqual(bad_name.status_code, 404)
        self.assertEqual(bad_slug.status_code, 404)
        self.assertEqual(cross_site.status_code, 403)

    def test_kaggle_pack_and_video_endpoints(self) -> None:
        from fastapi.testclient import TestClient

        from reel_workflow import kaggle_video, web

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "output" / "my-short"
            stills_dir = out_dir / "stills"
            video_dir = out_dir / "video"
            stills_dir.mkdir(parents=True)
            video_dir.mkdir(parents=True)
            (stills_dir / "scene-01.png").write_bytes(b"\xff\xd8\xff\xe0fake")
            (video_dir / "final.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
            (out_dir / "package.json").write_text(
                json.dumps(
                    {
                        "scenes": {
                            "scenes": [
                                {"number": 1, "duration_seconds": 3.5, "video_prompt": "Slow push in on coffee cup."},
                                {"number": 2, "duration_seconds": 9.0, "video_prompt": "Locked close-up on steam."},
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )
            pack_dir = kaggle_video.build_kaggle_pack(out_dir, mode="i2v", dataset_ref="alice/shorts-scene-pack")
            data = json.loads((pack_dir / "scenes.json").read_text(encoding="utf-8"))
            self.assertEqual(len(data["scenes"]), 2)
            self.assertEqual(data["scenes"][0]["mode"], "i2v")
            self.assertEqual(data["scenes"][0]["image"], "scene-01.png")
            self.assertTrue((pack_dir / "scene-01.png").is_file())
            self.assertEqual(data["scenes"][1]["mode"], "t2v")
            self.assertEqual((data["scenes"][0]["num_frames"] - 1) % 4, 0)
            self.assertEqual(data["scenes"][1]["num_frames"], 81)

            with patch.object(web, "ROOT", root), patch.object(kaggle_video, "ROOT", root):
                client = TestClient(web.app)
                status_res = client.get(
                    "/api/output/my-short/video",
                    headers={"Sec-Fetch-Site": "same-origin"},
                )
                mp4_res = client.get(
                    "/api/output/my-short/video/final.mp4",
                    headers={"Sec-Fetch-Site": "same-origin"},
                )
                bad_file = client.get(
                    "/api/output/my-short/video/secret.mp4",
                    headers={"Sec-Fetch-Site": "same-origin"},
                )
                cross = client.get("/api/output/my-short/video/final.mp4")
            self.assertEqual(status_res.status_code, 200)
            self.assertEqual(status_res.json()["final_video"], "final.mp4")
            self.assertTrue(status_res.json()["has_stills"])
            self.assertEqual(mp4_res.status_code, 200)
            self.assertEqual(mp4_res.headers["content-type"], "video/mp4")
            self.assertEqual(bad_file.status_code, 404)
            self.assertEqual(cross.status_code, 403)

    def test_modal_scenes_builder_uses_profile_and_stills(self) -> None:
        from reel_workflow import modal_video

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            stills_dir = out_dir / "stills"
            stills_dir.mkdir(parents=True)
            (stills_dir / "scene-01.png").write_bytes(b"\xff\xd8\xff\xe0fake")
            (out_dir / "package.json").write_text(
                json.dumps(
                    {
                        "scenes": {
                            "scenes": [
                                {"number": 1, "duration_seconds": 5.0, "video_prompt": "Slow push in."},
                                {"number": 2, "duration_seconds": 3.0, "video_prompt": "Close up."},
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )
            a14b = modal_video.build_modal_scenes(out_dir, mode="i2v", profile="a100_a14b")
            l4 = modal_video.build_modal_scenes(out_dir, mode="t2v", profile="l4_5b")
        self.assertEqual(a14b[0]["width"], 704)
        self.assertEqual(a14b[0]["height"], 1280)
        self.assertEqual(a14b[0]["mode"], "i2v")
        self.assertTrue(a14b[0]["image_b64"])
        self.assertEqual(a14b[1]["mode"], "t2v")
        self.assertEqual((a14b[0]["num_frames"] - 1) % 4, 0)
        self.assertEqual(l4[0]["width"], 704)
        self.assertEqual(l4[0]["height"], 1280)
        self.assertEqual(l4[0]["mode"], "t2v")

    def test_negative_prompt_splitter_and_creative_bible_package(self) -> None:
        from reel_workflow.policy import split_negative_instructions

        pos, neg = split_negative_instructions(
            "Slow push in on a quiet courtyard. Leave out readable text, logos, and a third person.",
            avoid="modern cars",
            base_negative="blurry",
        )
        self.assertNotIn("leave out", pos.lower())
        self.assertNotIn("logos", pos.lower())
        self.assertIn("blurry", neg.lower())
        self.assertIn("modern cars", neg.lower())
        self.assertIn("readable text", neg.lower())

        state = run_workflow("how bridges stay standing in wind", duration_seconds=30, offline_mode=True)
        self.assertIn("creative_bible", state)
        with tempfile.TemporaryDirectory() as tmp:
            root = write_package(state, Path(tmp) / "pack")
            self.assertTrue((root / "creative_bible.json").is_file())
            pkg = json.loads((root / "package.json").read_text(encoding="utf-8"))
            self.assertIn("creative_bible", pkg)

    def test_ass_captions_and_audio_endpoints(self) -> None:
        from fastapi.testclient import TestClient

        from reel_workflow import audio_mix, modal_video, web

        words = [
            {"word": "Stillness", "start": 0.0, "end": 0.5},
            {"word": "reveals", "start": 0.5, "end": 1.0},
            {"word": "what", "start": 1.0, "end": 1.3},
            {"word": "noise", "start": 1.3, "end": 1.7},
            {"word": "hides.", "start": 1.7, "end": 2.2},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "output" / "essay-short"
            audio_dir = out_dir / "audio"
            audio_dir.mkdir(parents=True)
            ass_path = audio_mix.write_ass_captions(words, audio_dir / "captions.ass", style="minimal_serif")
            content = ass_path.read_text(encoding="utf-8")
            self.assertIn("DejaVu Serif", content)
            self.assertIn(r"\fad(80,80)", content)
            self.assertIn("Stillness reveals", content)
            self.assertIn("hides.", content)

            (out_dir / "package.json").write_text(
                json.dumps(
                    {
                        "creative_bible": {"negative_prompt": "watermark, blurry"},
                        "scenes": {
                            "scenes": [
                                {
                                    "number": 1,
                                    "duration_seconds": 6.0,
                                    "audio_duration_seconds": 2.5,
                                    "video_prompt": "Calm dawn light.",
                                    "continuity_from_prev": False,
                                },
                                {
                                    "number": 2,
                                    "duration_seconds": 4.0,
                                    "audio_duration_seconds": 3.0,
                                    "video_prompt": "Gentle wind across water.",
                                    "continuity_from_prev": True,
                                },
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            a14b_single = modal_video.build_modal_scenes(
                out_dir,
                mode="t2v",
                profile="a100_a14b",
                chain=True,
                only_scene=2,
            )
            self.assertEqual(len(a14b_single), 1)
            self.assertEqual(a14b_single[0]["id"], "scene_02")
            self.assertEqual(a14b_single[0]["num_inference_steps"], 40)
            self.assertEqual(a14b_single[0]["guidance_scale"], 3.5)
            self.assertEqual(a14b_single[0]["guidance_scale_2"], 3.5)
            self.assertEqual(a14b_single[0]["flow_shift"], 5.0)
            self.assertEqual(a14b_single[0]["negative_prompt"], "watermark, blurry")
            self.assertTrue(a14b_single[0]["continuity_from_prev"])

            with patch.object(web, "ROOT", root):
                client = TestClient(web.app)
                info = client.get("/api/output/essay-short/audio", headers={"Sec-Fetch-Site": "same-origin"})
                ass_res = client.get("/api/output/essay-short/audio/captions.ass", headers={"Sec-Fetch-Site": "same-origin"})
                bad_res = client.get("/api/output/essay-short/audio/secret.wav", headers={"Sec-Fetch-Site": "same-origin"})
            self.assertEqual(info.status_code, 200)
            self.assertTrue(info.json()["has_captions"])
            self.assertEqual(ass_res.status_code, 200)
            self.assertEqual(bad_res.status_code, 404)

    def test_banned_phrase_fails_script_check(self) -> None:
        script = ScriptDraft(
            title="Bad short",
            hook="Stop scrolling for this",
            payoff="Done",
            description="x",
            lines=[
                {"role": "hook", "text": "Stop scrolling for this"},
                {"role": "payoff", "text": "Like and subscribe for more money tips"},
            ],
        )
        issues = deterministic_script_issues(script, 30)
        self.assertTrue(any("like and subscribe" in issue for issue in issues))


if __name__ == "__main__":
    unittest.main()
