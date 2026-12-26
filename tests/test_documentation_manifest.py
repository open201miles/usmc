"""Cross-check the documentation available to installed module readers."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_documentation_in_the_module_manifest_matches_the_published_files() -> None:
    manifest = json.loads((ROOT / "ellmos-module.v2.json").read_text(encoding="utf-8"))
    docs = manifest["docs"]
    assert docs["readme"] == "README.md"
    assert docs["doc_de"] == "README_de.md"
    languages = set(docs["languages"])
    assert {"de", "en"} <= languages <= set(manifest["languages"])
    assert len(languages) == len(docs["languages"])
    names = {"README.md" if lang == "en" else f"README_{lang}.md" for lang in languages}
    assert names == {path.name for path in ROOT.glob("README*.md")}
    index = (ROOT / docs["readme"]).read_text(encoding="utf-8")
    assert docs["changelog"] == "CHANGELOG.md"
    for name in sorted(names | {docs["changelog"]}):
        path = ROOT / name
        assert path.is_file() and not path.is_symlink()
        assert path.read_text(encoding="utf-8").strip(), name
        if name in names and name != docs["readme"]:
            assert f"({name})" in index, name

def test_readmes_link_to_tests_without_promising_a_fixed_pass_count() -> None:
    for path in ROOT.glob("README*.md"):
        text = path.read_text(encoding="utf-8")
        assert "pytest-blue.svg)](tests/)" in text, path.name
        assert "%20%7C%20100%25-brightgreen.svg" not in text, path.name
    assert (ROOT / "tests").is_dir()
