"""The release areas, the atlas and the 2010 case against the results stored in the page's data."""

import numpy as np
import pytest

from avalanche import atlas, ingraham, page_data, release_areas


def test_release_areas_match_the_page():
    lab, tab = release_areas.build(page_data.surface())
    stored, _ = page_data.release_areas()
    assert len(tab["id"]) == 10668
    assert np.array_equal(lab, stored)


def test_atlas_matches_the_page():
    """Forty slopes spread over the list, and the five longest runs."""
    steps = page_data.slopes()["atlas_steps"]
    ks = np.union1d(np.linspace(0, len(steps) - 1, 40).astype(int), np.argsort(steps)[-5:])
    worst = atlas.compare_with_page(atlas.run_many(atlas.Atlas(), ks, workers=1))
    assert max(worst.values()) < 1e-3, worst


def test_workers_are_refused_after_a_run():
    """Forking once the solver's threads have started would hang."""
    at = atlas.Atlas()
    at.run(0)
    with pytest.raises(RuntimeError, match="already run"):
        atlas.run_many(at, np.arange(2), workers=2)


def test_friction_table():
    assert atlas.friction(4999) == (0.29, 1500.0, 50.0)
    assert atlas.friction(5000) == (0.26, 2000.0, 50.0)
    assert atlas.friction(1e6) == (0.18, 3000.0, 50.0)


def test_2010_case():
    """The crown and slab follow from the surface, and the run matches the one the browser is checked against."""
    g, h0, case = page_data.case("ingraham2010")
    crown = ingraham.crown_point(g)
    assert list(crown) == case["crown_in_crop"]
    slab, origin = ingraham.slab(g, crown)
    assert np.array_equal(slab, h0)
    assert list(origin) == case["h0_origin_in_crop"]
    r = ingraham.run()[0]
    assert r["setting"] == ingraham.PUBLISHED
    assert r["lowest_point_m"] == pytest.approx(case["cpu_run"]["toe_reached_z"], abs=0.01)
    assert r["debris_toe_m"] == pytest.approx(case["cpu_run"]["debris_toe_z"], abs=0.01)
    assert r["max_speed_m_s"] == pytest.approx(case["cpu_run"]["max_speed"], rel=1e-4)


def test_byte_planes_round_trip():
    a = np.arange(12, dtype="<f4")
    assert np.array_equal(page_data.unshuffled(page_data.shuffled(a), "<f4"), a)


def test_stored_settings_match_the_code():
    m = page_data.manifest()["atlas"]
    assert m["cohesion_pa"] == atlas.COHESION_PA
    assert m["foot_min_m"] == atlas.FOOT_MIN
    assert [tuple(r) for r in m["frequent"]][:3] == list(atlas.FREQUENT[:3])
    assert [r[1:] for r in m["frequent"]] == [list(r[1:]) for r in atlas.FREQUENT]


def test_export_of_another_number_of_areas(tmp_path, monkeypatch):
    """The files can be read back, and only the number of areas changes in the manifest."""
    n = 3
    m = page_data.manifest()
    lab = np.zeros((m["labels"]["ny"], m["labels"]["nx"]), np.int32)
    lab[0, :n] = range(1, n + 1)
    tab = {c: np.arange(n) for c in ("x", "y", "z", "zmin", "zmax", "slope", "aspect", "area_m2", "cells")}
    tab |= {"id": np.arange(1, n + 1), "box": np.zeros((n, 4), np.int64)}
    stats = np.zeros((n, len(atlas.COLS)))
    stats[:, atlas.COLS.index("k")] = [2, 0, 1]
    stats[:, atlas.COLS.index("drop_m")] = [30, 10, 20]
    runs = {"cols": np.array(atlas.COLS), "stats": stats, "ptr": np.arange(n + 1), "idx": np.arange(n)}
    page_data.write_release_areas(lab, tab, runs, tmp_path)

    old = (page_data.PAGE / "manifest.json").read_text(encoding="utf-8")
    new = (tmp_path / "manifest.json").read_text(encoding="utf-8")
    assert new == old.replace(f'"count": {m["slopes"]["count"]}', f'"count": {n}')
    monkeypatch.setattr(page_data, "PAGE", tmp_path)
    assert page_data.slopes()["atlas_drop_m"].tolist() == [10, 20, 30]
    assert np.array_equal(page_data.labels(), lab)
