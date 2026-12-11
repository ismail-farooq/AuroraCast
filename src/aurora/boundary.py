"""where the aurora's edge is near a place. standard library only, so the chatbot's
serverless function on vercel can use it without numpy or pandas (serve.py re-exports it)
"""

from __future__ import annotations


def boundary_at(oval: dict, lat: float, lon: float) -> dict:
    """for a given lat/lon, finds the oval edge at the nearest longitude and says if the
    place is under/inside the oval (poleward of the edge)"""

    hemi = "N" if lat >= 0 else "S"
    pts = [b for b in oval["boundary"] if b["hemi"] == hemi]
    if not pts:
        return {"hemi": hemi, "boundary_lat": None, "poleward": False}
    b = min(pts, key=lambda p: abs(((p["lon"] - lon + 180) % 360) - 180))
    edge = b["lat"]
    return {
        "hemi": hemi,
        "grid_lon": b["lon"],
        "boundary_lat": edge,
        "boundary_lat_range": [b["lat_lo"], b["lat_hi"]],
        "poleward": edge is not None and abs(lat) >= abs(edge),
        "degrees_from_boundary": None if edge is None else round(abs(lat) - abs(edge), 1),
    }
