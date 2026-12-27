"""On-demand fiction planning using Modal Functions compute."""
import modal

app = modal.App("shorts-story-planner")
image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
    .entrypoint([])
    .pip_install("vllm==0.11.2")
    .env({"HF_HOME": "/cache/huggingface", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
)
cache = modal.Volume.from_name("shorts-wan-cache", create_if_missing=True)


@app.cls(image=image, gpu=["L4", "A10"], volumes={"/cache": cache}, max_containers=1, timeout=900)
class Planner:
    @modal.enter()
    def load(self):
        from vllm import LLM

        self.model = LLM(model="Qwen/Qwen2.5-7B-Instruct-AWQ", max_model_len=24576,
                         dtype="float16", max_num_seqs=1, enforce_eager=True)

    @modal.method()
    def draft(self, schema: dict, system: str, user: str, max_tokens: int = 8000) -> str | None:
        import time
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        t0 = time.monotonic()
        params = SamplingParams(temperature=0.45, repetition_penalty=1.08, max_tokens=max_tokens,
                                structured_outputs=StructuredOutputsParams(json=schema))
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        print(f"[story_planner] draft start max_tokens={max_tokens}", flush=True)
        completion = self.model.chat(messages, sampling_params=params, use_tqdm=False)[0].outputs[0]
        dt = time.monotonic() - t0
        print(f"[story_planner] draft done in {dt:.1f}s reason={completion.finish_reason} "
              f"chars={len(completion.text)}", flush=True)
        if completion.finish_reason == "length":
            print(f"[story_planner] tail={completion.text[-240:]!r}", flush=True)
            return None
        return completion.text
