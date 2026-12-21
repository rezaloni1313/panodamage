"""GeoPackage export of the PCI script: two layers, same CRS, rewritten on each run."""
import os
import sys

import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import LineString, box  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from pci_section import write_gpkg  # noqa: E402


def test_write_gpkg(tmp_path):
    units = gpd.GeoDataFrame({"unit_id": ["U1"], "pci_ai": [55.0]}, geometry=[box(0, 0, 15, 15)], crs="EPSG:25832")
    ai = gpd.GeoDataFrame({"cls": ["crack"], "n_panos": [3], "severity": ["medium"]},
                          geometry=[LineString([(1, 1), (5, 1)])], crs="EPSG:25832")
    ai_path = tmp_path / "ai.geojson"
    ai.to_file(ai_path, driver="GeoJSON")
    out = tmp_path / "pci_ai.gpkg"
    write_gpkg(str(out), units, str(ai_path))
    write_gpkg(str(out), units, str(ai_path))           # a second run rewrites, never appends
    u = gpd.read_file(out, layer="pci_units")
    d = gpd.read_file(out, layer="ai_damages")
    assert len(u) == 1 and len(d) == 1
    assert u.crs.to_epsg() == 25832 and d.crs.to_epsg() == 25832
    assert d["severity"].iloc[0] == "medium" and u["pci_ai"].iloc[0] == 55.0
