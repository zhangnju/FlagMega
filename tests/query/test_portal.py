# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from flagmega.query import build_codebase_graph, load_example_catalog, query_ext, query_recipe, query_target
from flagmega.query import query_where, render_portal_pages

ROOT = Path(__file__).resolve().parents[2]


def test_catalog_matches_all_runnable_examples():
    catalog = load_example_catalog(ROOT, {})
    directories = sorted(path.parent for path in (ROOT / "examples").glob("*/*/README.md"))
    assert len(directories) == len(catalog) == 16
    assert {entry["directory"] for entry in catalog} == set(directories)
    assert len({entry["id"] for entry in catalog}) == 16
    assert len({entry["flagrelease"]["release_id"] for entry in catalog}) == 16
    for entry in catalog:
        directory = entry["directory"]
        readme = (directory / "README.md").read_text()
        assert entry["schema"] == "flagmega.example-catalog/v1"
        assert entry["model"]["checkpoint"] in readme
        assert all((directory / figure).is_file() for figure in entry["figures"])
        published = directory / "artifacts/published.json"
        assert entry["published_artifact"] == ("artifacts/published.json" if published.is_file() else None)
        assert entry["flagrelease"] == {
            "release_id": entry["flagrelease"]["release_id"], "status": "source_only",
            "url": None, "sha256": None, "flagtree_ref": None,
        }
        for command in entry["commands"].values():
            if command:
                assert command in readme
        if performance := entry["performance"]:
            assert performance["value"] in readme
            assert performance["boundary"] in readme
            baselines = list(performance.get("additional_baselines", ()))
            if performance["baseline"] is not None:
                baselines.append(performance["baseline"])
            for baseline in baselines:
                assert baseline["value"] in readme
                assert baseline["speedup"] in readme


def _release_index(release_id):
    return {
        "schema": "flagmega.flagrelease-index/v1",
        "releases": {
            release_id: {
                "status": "available",
                "url": f"https://flagrelease.example/flagmega/{release_id}.tar.zst",
                "sha256": "a" * 64,
                "flagtree_ref": "flagtree-test-revision",
                "size_bytes": 100,
            },
        },
    }


@pytest.fixture(scope="module")
def portal():
    return render_portal_pages(ROOT, "docs/portal", {})


def test_flagrelease_overlay_is_read_only_and_discovered(monkeypatch, tmp_path):
    original = load_example_catalog(ROOT, {})[0]
    release_id = original["flagrelease"]["release_id"]
    index = _release_index(release_id)
    release = index["releases"][release_id]
    index_path = tmp_path / "ci" / "flagrelease-index.json"
    index_path.parent.mkdir()
    index_path.write_text(json.dumps(index))
    monkeypatch.delenv("FLAGMEGA_FLAGRELEASE_INDEX", raising=False)
    example = original["directory"]
    copied_example = tmp_path / example.relative_to(ROOT)
    copied_example.parent.mkdir(parents=True)
    copied_example.symlink_to(example, target_is_directory=True)
    assert load_example_catalog(tmp_path)[0]["flagrelease"] == {"release_id": release_id, **release}
    assert load_example_catalog(tmp_path, index_path)[0]["flagrelease"] == {"release_id": release_id, **release}

    monkeypatch.setenv("FLAGMEGA_FLAGRELEASE_INDEX", str(index_path))
    pages, _ = render_portal_pages(ROOT)
    detail = pages[f"models/{original['id']}.md"]
    for value in (release["url"], release["sha256"], release["flagtree_ref"], "curl ", "tar ",
                  "flagmega artifact verify", "flagmega artifact run"):
        assert value in detail
    assert 'data-status="available"' in pages["models/index.md"]
    assert "FlagRelease Prebuilt" in pages["models/index.md"]
    assert "Build from Source" in pages["models/index.md"]
    assert load_example_catalog(ROOT, {})[0] == original


def test_live_vendor_matrix_uses_query_results(portal):
    matrix = portal[0]["vendors/matrix.md"]
    graph = build_codebase_graph(ROOT)
    for target in query_target(graph, ROOT)["targets"]:
        assert target["name"] in matrix
        assert f'{target["path"]}#L{target["line"]}' in matrix
    for name in ("Target", "CodegenBackend", "DeviceHal", "TargetPipelineExtension", "CompilerHost",
                 "RuntimeHost", "BaseCallGraphRuntime"):
        extension = query_ext(graph, ROOT, name)
        assert f'{extension["path"]}#L{extension["line"]}' in matrix
        assert all(item["name"] in matrix for item in extension["implementations"])
    for role in ("target", "target-pass", "microkernel", "template", "hal", "runtime-kernel", "cuda-asset"):
        assert query_where(role)["directory"] in matrix
    for recipe_id in ("add-target", "add-microkernel"):
        recipe = query_recipe(recipe_id)
        assert all(step["path_pattern"] in matrix for step in recipe["steps"])
        assert all(command in matrix for command in recipe["verify_commands"])


def test_virtual_pages_and_figures(portal):
    pages, assets = portal
    for entry in load_example_catalog(ROOT, {}):
        example_id = entry["id"]
        detail = pages[f"models/{example_id}.md"]
        assert f"]({example_id}.md)" in pages["models/index.md"]
        assert f"/blob/docs/portal/{entry['directory'].relative_to(ROOT).as_posix()}/README.md" in detail
        for source in (entry["directory"] / "figures").glob("*.svg"):
            assert assets[f"models/assets/{example_id}/{source.name}"] == source
        for figure in entry["figures"]:
            assert f"](assets/{example_id}/{Path(figure).name})" in detail
    assert not (ROOT / "docs/models").exists()


def test_strict_site_includes_catalog_nav_and_assets(tmp_path, portal, monkeypatch):
    pytest.importorskip("mkdocs")
    pytest.importorskip("material")
    monkeypatch.delenv("FLAGMEGA_FLAGRELEASE_INDEX", raising=False)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/build_docs_site.py"), "--strict", "--output", str(tmp_path)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    catalog = (tmp_path / "models/index.html").read_text()
    assert 'data-catalog-filter="target"' in catalog
    assert "All Examples" in catalog
    for entry in load_example_catalog(ROOT, {}):
        example_id = entry["id"]
        assert f'<td><a href="{example_id}/">' in catalog
        assert f'<a href="{example_id}/" class="md-nav__link">' in catalog
        detail = (tmp_path / "models" / example_id / "index.html").read_text()
        assert re.search(r'<h2 id=".*">.*Build from Source', detail)
        for figure in entry["figures"]:
            assert f'src="../assets/{example_id}/{Path(figure).name}"' in detail
    assert all((tmp_path / uri).read_bytes() == path.read_bytes() for uri, path in portal[1].items())
