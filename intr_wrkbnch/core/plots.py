"""Tiny helpers that return Plotly figure dicts (rendered by plotly.js in the page)."""
from __future__ import annotations


def _lay(title, xlabel=None, ylabel=None, **kw):
    lay = {"title": {"text": title}, "margin": {"l": 60, "r": 20, "t": 40, "b": 50}}
    if xlabel:
        lay["xaxis"] = {"title": {"text": xlabel}}
    if ylabel:
        lay["yaxis"] = {"title": {"text": ylabel}}
    lay.update(kw)
    return lay


def _lay3d(title, labels, height):
    axes = {f"{a}axis": {"title": {"text": t}} for a, t in zip("xyz", labels)}
    return {"title": {"text": title}, "margin": {"l": 0, "r": 0, "t": 40, "b": 0}, "height": height, "scene": axes}


def heatmap(z, x=None, y=None, title="", xlabel=None, ylabel=None, text=None, colorscale="Viridis",
            zmin=None, zmax=None, height=None):
    tr = {"type": "heatmap", "z": z, "colorscale": colorscale}
    if x is not None:
        tr["x"] = x
    if y is not None:
        tr["y"] = y
    if text is not None:
        tr["text"] = text
        tr["texttemplate"] = "%{text}"
        tr["hovertemplate"] = "%{y} | %{x}<br>%{text} (%{z:.3f})<extra></extra>"
    if (zmin is None) != (zmax is None):                         # plotly ignores one limit without the other
        vals = [float(v) for row in z for v in row if v is not None and v == v]
        if vals and zmin is None and min(vals) < zmax:
            zmin = min(vals)
        elif vals and zmax is None and max(vals) > zmin:
            zmax = max(vals)
    if zmin is not None:
        tr["zmin"] = zmin
    if zmax is not None:
        tr["zmax"] = zmax
    lay = _lay(title, xlabel, ylabel)
    if height:
        lay["height"] = height
    return {"data": [tr], "layout": lay}


def lines(series: dict, x=None, title="", xlabel=None, ylabel=None, mode="lines+markers"):
    data = [{"type": "scatter", "mode": mode, "name": name, "y": ys, **({"x": x} if x is not None else {})}
            for name, ys in series.items()]
    return {"data": data, "layout": _lay(title, xlabel, ylabel)}


def bars(labels, values, title="", xlabel=None, ylabel=None):
    return {"data": [{"type": "bar", "x": labels, "y": values}], "layout": _lay(title, xlabel, ylabel)}


def hist(values, title="", xlabel=None, nbins=80):
    return {"data": [{"type": "histogram", "x": values, "nbinsx": nbins}], "layout": _lay(title, xlabel, "count")}


def surface(z, x=None, y=None, title="", xlabel="x", ylabel="y", zlabel="z", colorscale="Viridis"):
    """3D surface; z[i][j] is at (x[j], y[i])."""
    tr = {"type": "surface", "z": z, "colorscale": colorscale}
    if x is not None:
        tr["x"] = x
    if y is not None:
        tr["y"] = y
    return {"data": [tr], "layout": _lay3d(title, (xlabel, ylabel, zlabel), 520)}


def scatter3d(groups: dict, title="", labels=("PC1", "PC2", "PC3"), mode="markers", size=3):
    """groups: name -> {"x": [...], "y": [...], "z": [...], "text": [...]?}."""
    data = [{"type": "scatter3d", "mode": mode, "name": n, "marker": {"size": size}, **g} for n, g in groups.items()]
    return {"data": data, "layout": _lay3d(title, labels, 560)}


def network(nodes: list[dict], edges: list[dict], title=""):
    """nodes: {"id","x","y","label","group"?}; edges: {"src","dst","w"}. Two-column feature graph."""
    pos = {n["id"]: (n["x"], n["y"]) for n in nodes}
    wmax = max([abs(e["w"]) for e in edges] or [1]) or 1
    data = []
    for e in edges:
        (x0, y0), (x1, y1) = pos[e["src"]], pos[e["dst"]]
        data.append({"type": "scatter", "mode": "lines", "x": [x0, x1], "y": [y0, y1], "hoverinfo": "text",
                     "text": f"{e['src']} → {e['dst']}: {e['w']:.3g}", "showlegend": False,
                     "line": {"width": 0.5 + 6 * abs(e["w"]) / wmax,
                              "color": "rgba(31,119,180,0.6)" if e["w"] >= 0 else "rgba(214,39,40,0.6)"}})
    data.append({"type": "scatter", "mode": "markers+text", "x": [n["x"] for n in nodes],
                 "y": [n["y"] for n in nodes], "text": [n["label"] for n in nodes], "textposition": "middle right",
                 "marker": {"size": 12}, "showlegend": False, "hovertext": [n.get("hover", n["label"]) for n in nodes]})
    lay = _lay(title)
    lay.update(height=max(400, 28 * max(1, len(nodes) // 2)), xaxis={"visible": False, "range": [-0.3, 1.8]},
               yaxis={"visible": False})
    return {"data": data, "layout": lay}


def table(columns, rows):
    return {"columns": list(columns), "rows": [list(r) for r in rows]}
