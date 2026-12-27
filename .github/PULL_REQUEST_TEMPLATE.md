## Summary
-

## Verification
- [ ] `python -m unittest discover -s tests -v` passes
- [ ] `python -m py_compile reel_workflow/*.py modal_app/*.py scripts/*.py` passes
- [ ] `node --check reel_workflow/static/app.js docs/app.js` passes (if UI/site changed)
- [ ] `wan22_mcp.py` still runs standalone without `.env`, FastAPI, or Modal imports at module load
- [ ] Measured benchmark metrics remain strictly separated from subjective reviewer scores (if benchmarks changed)

## GPU cost / license notes
List any new model weights (must be commercial-friendly Apache-2.0 / MIT) or estimated Modal GPU cost if applicable.
