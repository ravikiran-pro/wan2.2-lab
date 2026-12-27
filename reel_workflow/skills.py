from pathlib import Path

ROOT_SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"
SKILLS_DIR = Path(__file__).resolve().parent / "skills"
UPSTREAM_DIR = SKILLS_DIR / "upstream"


def _skill_folder(name: str) -> Path:
    root_cand = ROOT_SKILLS_DIR / name
    if root_cand.is_dir():
        return root_cand
    return SKILLS_DIR / name

PROMPT_RULES = """
App rules for this run:
- The topic and target duration are already chosen. Do not ask the user a question.
- Do not write files, spawn agents, call tools, or mention a product.
- Return only the structured result this step asks for.
- If a skill gives a length, word count, or duration that conflicts with the requested duration and word budget, use the requested duration and word budget.
- A step that cannot run here, such as rendering, audio mix, upload, or a separate review agent, is skipped. Apply the writing and review rules that can be judged from the script, claims, and scene sheet.
""".strip()


def _strip_frontmatter(text: str) -> str:
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return text.strip()


def load_skill(name: str) -> str:
    path = _skill_folder(name) / "SKILL.md"
    return _strip_frontmatter(path.read_text(encoding="utf-8"))


def load_skill_with_refs(name: str, refs: tuple[str, ...] | list[str] | None = None) -> str:
    folder = _skill_folder(name)
    chunks = [_strip_frontmatter((folder / "SKILL.md").read_text(encoding="utf-8"))]
    ref_dir = folder / "references"
    if ref_dir.is_dir():
        if refs is None:
            for path in sorted(ref_dir.glob("*.md")):
                chunks.append(path.read_text(encoding="utf-8").strip())
        else:
            for ref in refs:
                ref_name = ref if ref.endswith(".md") else f"{ref}.md"
                path = ref_dir / ref_name
                if path.is_file():
                    chunks.append(path.read_text(encoding="utf-8").strip())
    return "\n\n".join(chunks)


def load_upstream(name: str) -> str:
    folder = UPSTREAM_DIR / name
    chunks = [_strip_frontmatter((folder / "SKILL.md").read_text(encoding="utf-8"))]
    references = folder / "references"
    if references.is_dir():
        for path in sorted(references.glob("*.md")):
            chunks.append(path.read_text(encoding="utf-8").strip())
    return "\n\n".join(chunks)


def skill_prompt(*parts: str) -> str:
    return "\n\n".join([PROMPT_RULES, *[part for part in parts if part]])
