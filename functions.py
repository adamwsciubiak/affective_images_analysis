"""Shared analysis functions for all studies and datasets."""

import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def center_within(df: pd.DataFrame, cols: list[str], by: str | list[str]) -> pd.DataFrame:
    """Center `cols` within the groups defined by `by` (e.g. within each participant).

    Each value minus the mean of its group in that column. Missing values are skipped
    when computing the means and stay missing. Returns a data frame with `cols`,
    aligned with `df.index`.
    """
    return df[cols] - df.groupby(by)[cols].transform("mean")


# ---------------------------------------------------------------------------
# Description
# ---------------------------------------------------------------------------

def describe_ratings(df: pd.DataFrame, cols: list[str], floor: float = 1) -> pd.DataFrame:
    """Mean, SD, median and the percentage of ratings equal to `floor` (the lowest scale value)."""
    return pd.DataFrame({
        "mean": df[cols].mean(),
        "SD": df[cols].std(),
        "median": df[cols].median(),
        f"% = {floor:g}": (df[cols] == floor).mean() * 100,
    })


def plot_distributions(df: pd.DataFrame, cols: list[str], discrete: bool = False,
                       colors: dict | None = None, ncols: int = 4, bins: int = 48,
                       title: str | None = None):
    """One small plot per column, all with the same y axis (% of rows).

    discrete=True: a bar for each distinct value (e.g. a 1–7 rating scale);
    otherwise a histogram with `bins` bins. colors: {column: color}.
    """
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, col in zip(axes.flat, cols):
        color = colors.get(col) if colors else None
        values = df[col].dropna()
        if discrete:
            shares = values.value_counts(normalize=True).sort_index() * 100
            ax.bar(shares.index, shares.values, width=0.8, color=color)
            ax.set_xticks(shares.index)
        else:
            ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)), color=color)
        ax.set_title(col)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    for ax in axes.flat[len(cols):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("% of ratings")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_distribution_overlay(datasets: dict[str, pd.DataFrame], cols: list[str], bins: np.ndarray | int = 24,
                              colors: list[str] | None = None, ncols: int = 4, title: str | None = None,
                              ylabel: str = "% of rows"):
    """One small plot per column with the distributions of several data sets overlaid (% of rows).

    datasets: {legend label: data frame}; bins: bin edges or a number of bins (shared by all panels);
    colors: one per data set (default: blue, orange, green). All panels share the x and y axes.
    """
    colors = colors or ["#4C72B0", "#DD8452", "#55A868"]
    if isinstance(bins, int):
        values = pd.concat([df[cols] for df in datasets.values()]).to_numpy()
        bins = np.linspace(np.nanmin(values), np.nanmax(values), bins + 1)
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, col in zip(axes.flat, cols):
        for (label, df), color in zip(datasets.items(), colors):
            values = df[col].dropna()
            ax.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)),
                    histtype="stepfilled", alpha=0.45, color=color, edgecolor=color, linewidth=1.2, label=label)
        ax.set_title(col)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    for ax in axes.flat[len(cols):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper right", frameon=False)
    if title:
        fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    plt.show()


def plot_correlation_heatmaps(datasets: dict[str, pd.DataFrame], cols: list[str],
                              method: str = "spearman") -> dict[str, pd.DataFrame]:
    """Correlation matrices of `cols`, one heatmap per data set, side by side.

    datasets: {panel title: data frame}. Only the lower triangle is shown; the color scale
    is fixed to -1…1 so panels are comparable. Returns {panel title: correlation matrix}.
    """
    n = len(cols)
    fig, axes = plt.subplots(1, len(datasets), figsize=(0.6 * n * len(datasets) + 1.5, 0.55 * n + 1),
                             squeeze=False)
    corrs = {}
    for ax, (name, data) in zip(axes.flat, datasets.items()):
        corr = data[cols].corr(method=method)
        lower = corr.iloc[1:, :-1]  # without the diagonal: drop the empty first row and last column
        sns.heatmap(lower, mask=np.triu(np.ones_like(lower, dtype=bool), k=1), vmin=-1, vmax=1, center=0,
                    cmap="coolwarm", annot=True, fmt=".2f", annot_kws={"size": 7}, square=True,
                    cbar_kws={"shrink": 0.7}, ax=ax)
        ax.set_title(f"{name}: {method.capitalize()}")
        corrs[name] = corr
    fig.tight_layout()
    plt.show()
    return corrs


# ---------------------------------------------------------------------------
# Pre-testing (clusterability)
# ---------------------------------------------------------------------------

def clusterability_tests(df: pd.DataFrame, cols: list[str], runs: list[dict],
                         rscript: str = "C:/Program Files/R/R-4.4.2/bin/Rscript.exe") -> pd.DataFrame:
    """Clusterability tests of `df[cols]` with the R package `clusterability` (Neville et al., 2026).

    runs: one dictionary per test, {argument of the R function clusterabilitytest(): value}, e.g.
    {"test": "dip", "reduction": "pca", "pca_scale": False}. An argument that is not given takes the
    default of the package, and the defaults standardize the variables.
    Runs `clusterability.R` (next to this file); an error in R, including an invalid argument, is raised here.
    Returns `runs` as a data frame with `statistic` (dip, or the critical bandwidth of Silverman's test),
    `p_value`, `message` (from R) and `version` (of the package).
    """
    # R reads TRUE / FALSE as logical values, but not Python's True / False
    r_runs = pd.DataFrame(runs).map(lambda v: str(v).upper() if isinstance(v, (bool, np.bool_)) else v)
    with tempfile.TemporaryDirectory() as folder:
        data_csv, runs_csv, results_csv = (Path(folder) / f for f in ("data.csv", "runs.csv", "results.csv"))
        df[cols].to_csv(data_csv, index=False)
        r_runs.to_csv(runs_csv, index=False)
        script = Path(__file__).with_name("clusterability.R")
        done = subprocess.run([rscript, script, data_csv, runs_csv, results_csv],
                              capture_output=True, text=True, errors="replace")
        if done.returncode != 0:
            raise RuntimeError(f"clusterability.R failed:\n{done.stderr}")
        return pd.read_csv(results_csv)


# ---------------------------------------------------------------------------
# Comparing structures (matrices of correlations or distances)
# ---------------------------------------------------------------------------

def significance_stars(p: float) -> str:
    """'***' for p < .001, '**' for p < .01, '*' for p < .05, '' otherwise."""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def mantel_tests(matrices: dict[str, np.ndarray], n_perm: int = 9999,
                 seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spearman correlation between every pair of square matrices, with a Mantel permutation test.

    matrices: {name: square symmetric matrix}, all of the same size and with the items (rows and
    columns) in the same order, e.g. distance matrices of the same images, or correlation matrices
    of the same variables. Only the cells above the diagonal are compared.
    Mantel test (one-sided): the items of the second matrix are shuffled (rows and columns together)
    `n_perm` times; p = (1 + number of shuffled r >= observed r) / (n_perm + 1).
    Returns (r, p) as square data frames (diagonal: r = 1, p = NaN).
    """
    names = list(matrices)
    n = len(next(iter(matrices.values())))
    rows, cols = np.triu_indices(n, k=1)

    def standardized_ranks(m):
        ranks = np.zeros((n, n))
        ranks[rows, cols] = pd.Series(np.asarray(m)[rows, cols]).rank().to_numpy()
        ranks += ranks.T
        v = ranks[rows, cols]
        return ranks, v.mean(), v.std()  # shuffling the items does not change the mean and SD

    ranked = {name: standardized_ranks(m) for name, m in matrices.items()}
    z = np.array([(ranks[rows, cols] - mu) / sd for ranks, mu, sd in ranked.values()])
    # Pearson correlation of ranks = Spearman correlation
    r_obs = z @ z.T / z.shape[1]

    rng = np.random.default_rng(seed)
    exceed = np.zeros_like(r_obs)
    for _ in range(n_perm):
        perm = rng.permutation(n)
        z_perm = []
        for ranks, mu, sd in ranked.values():
            z_perm.append((ranks[perm[rows], perm[cols]] - mu) / sd)  # same values, shuffled items
        exceed += (z @ np.array(z_perm).T / z.shape[1]) >= r_obs - 1e-12
    p = (1 + exceed) / (n_perm + 1)
    p = np.triu(p, 1) + np.triu(p, 1).T  # p of (A unchanged, B shuffled) for A above B
    np.fill_diagonal(p, np.nan)
    return pd.DataFrame(r_obs, names, names), pd.DataFrame(p, names, names)


def plot_similarity_heatmap(r: pd.DataFrame, p: pd.DataFrame, title: str, vmin: float = 0.5):
    """Heatmap of a square similarity matrix (e.g. from `mantel_tests`): r with significance stars.

    Only the lower triangle is shown. Colors: the positive (red) half of the `coolwarm` scale of the
    correlation heatmaps, stretched over `vmin`…1 so that differences between high values are visible
    (values below `vmin` get the lightest color).
    """
    from matplotlib.colors import LinearSegmentedColormap

    reds = LinearSegmentedColormap.from_list("coolwarm_upper", plt.get_cmap("coolwarm")(np.linspace(0.5, 1, 128)))
    labels = r.round(2).astype(str) + p.map(lambda v: "" if np.isnan(v) else "\n" + significance_stars(v))
    lower, labels = r.iloc[1:, :-1], labels.iloc[1:, :-1]  # without the diagonal: drop the empty first row and last column
    mask = np.triu(np.ones_like(lower, dtype=bool), k=1)
    size = 0.9 * len(lower) + 2
    fig, ax = plt.subplots(figsize=(size, size * 0.8))
    sns.heatmap(lower, mask=mask, annot=labels, fmt="", cmap=reds, vmin=vmin, vmax=1, square=True,
                linewidths=1, linecolor="white", cbar_kws={"shrink": 0.7, "label": "Spearman r"},
                annot_kws={"size": 9}, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    plt.show()


def pca_projection(datasets: dict[str, pd.DataFrame], cols: list[str], reference: str,
                   n_components: int = 2) -> tuple[dict[str, pd.DataFrame], np.ndarray]:
    """PCA fitted on the `reference` data set; every data set projected onto its axes.

    PCA on the centered, unscaled `cols`. Returns ({name: scores, columns "PC1", "PC2", …, index as the
    data set}, the share of the reference data set's variance on each component).
    """
    from sklearn.decomposition import PCA

    pca = PCA(n_components=n_components).fit(datasets[reference][cols])
    names = [f"PC{i + 1}" for i in range(n_components)]
    scores = {name: pd.DataFrame(pca.transform(df[cols]), index=df.index, columns=names)
              for name, df in datasets.items()}
    return scores, pca.explained_variance_ratio_


# ---------------------------------------------------------------------------
# Interactive plots with an image preview
#
# Thumbnails are served by a small local web server running in the background of the kernel
# (start_image_server), so the images are not stored in the notebook. The plots only refer to the
# images by URL, which carries over to a Streamlit app (served there by Streamlit's static files).
# After a kernel restart the server is gone until start_image_server runs again; the plots then
# say so in the tooltip.
# ---------------------------------------------------------------------------

_IMAGE_SERVERS = globals().get("_IMAGE_SERVERS", {})  # {folder: base URL}; one server per folder


def start_image_server(folder, thumb_size: int = 320) -> str:
    """Start (once per folder) a local web server with thumbnails of the images in `folder`.

    URLs: /img/<file name> -> JPEG thumbnail (longer side `thumb_size` px); /plotly.min.js -> plotly.js
    of the installed plotly package (no internet needed); /ping -> "ok". The port is fixed per folder,
    so plots made before a kernel restart work again once the server is started again.
    Returns the base URL, e.g. "http://127.0.0.1:23456".
    """
    import io
    import threading
    import zlib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import unquote, urlparse

    import plotly
    from PIL import Image

    root = Path(folder).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {root}")
    if root in _IMAGE_SERVERS:
        return _IMAGE_SERVERS[root]
    plotly_js = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    thumbs = {}

    def thumbnail(name):
        path = root / Path(name).name  # only files inside `root`
        if name not in thumbs:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((thumb_size, thumb_size))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=85)
            thumbs[name] = buf.getvalue()
        return thumbs[name]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            try:
                if path == "/ping":
                    body, ctype = b"ok", "text/plain"
                elif path == "/plotly.min.js":
                    body, ctype = plotly_js.read_bytes(), "text/javascript"
                elif path.startswith("/img/"):
                    body, ctype = thumbnail(path[5:]), "image/jpeg"
                else:
                    raise FileNotFoundError(path)
            except OSError:  # missing file or a file PIL cannot open
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")  # /ping is fetched from the notebook page
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass  # no log line per request in the cell output

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = False  # on Windows, reuse would let two kernels share a port

    port = 20000 + zlib.crc32(str(root).encode()) % 20000
    try:
        server = Server(("127.0.0.1", port), Handler)
    except OSError:  # port taken (e.g. by another notebook): any free port
        server = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _IMAGE_SERVERS[root] = f"http://127.0.0.1:{server.server_address[1]}"
    return _IMAGE_SERVERS[root]


_TOOLTIP_HTML = """
<div id="__UID__" style="position:relative; display:inline-block">
  <div class="plot"></div>
  <div class="tip" style="position:absolute; display:none; z-index:1000; pointer-events:none; background:#fff;
       color:#222; border:1px solid #aaa; border-radius:4px; padding:6px; font:12px/1.35 sans-serif;
       box-shadow:0 2px 8px rgba(0,0,0,.3); max-width:__BOX__px">
    <img style="display:none; max-width:__THUMB__px; max-height:__THUMB__px; margin-bottom:4px">
    <div class="msg" style="display:none; color:#b00; font-style:italic; margin-bottom:4px"></div>
    <div class="txt"></div>
  </div>
</div>
<script>
(function () {
  var root = document.getElementById("__UID__"), box = root.querySelector(".plot");
  var tip = root.querySelector(".tip"), img = tip.querySelector("img");
  var msg = tip.querySelector(".msg"), txt = tip.querySelector(".txt");
  var fig = __FIG__, base = __BASE__, mouse = {x: 0, y: 0};
  var NO_SERVER = "Image server is not running (e.g. after a kernel restart): " +
                  "run the cell 'Image preview server' at the top of the notebook.";
  function load(src) {
    return new Promise(function (ok, fail) {
      var s = document.createElement("script");
      s.src = src; s.onload = ok; s.onerror = fail; document.head.appendChild(s);
    });
  }
  if (!window._plotlyReady) {
    window._plotlyReady = window.Plotly ? Promise.resolve() :
      load(base + "/plotly.min.js").catch(function () { return load(__CDN__); })
        .catch(function (e) { window._plotlyReady = null; throw e; });
  }
  function place() {  // next to the cursor, kept inside the plot
    var r = root.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
    var x = mouse.x - r.left + 16, y = mouse.y - r.top + 16;
    if (x + w > r.width) x = mouse.x - r.left - w - 16;
    if (y + h > r.height) y = r.height - h;
    tip.style.left = Math.max(0, x) + "px"; tip.style.top = Math.max(0, y) + "px";
  }
  function note(text) { msg.textContent = text; msg.style.display = text ? "block" : "none"; }
  img.onload = function () { img.style.display = "block"; note(""); place(); };
  img.onerror = function () {
    img.style.display = "none";
    fetch(base + "/ping").then(function (r) {
      note(r.ok ? "Image file not found in the image folder." : NO_SERVER); place();
    }).catch(function () { note(NO_SERVER); place(); });
  };
  window._plotlyReady.then(function () {
    return Plotly.newPlot(box, fig.data, fig.layout, {responsive: true});
  }).then(function (gd) {
    gd.addEventListener("mousemove", function (e) {
      mouse = {x: e.clientX, y: e.clientY}; if (tip.style.display === "block") place();
    });
    gd.on("plotly_hover", function (e) {
      var p = e.points[0], cd = p.customdata;
      if (!cd) { tip.style.display = "none"; return; }
      txt.innerHTML = cd[1];
      var src = base + "/img/" + encodeURIComponent(cd[0]);
      if (img.getAttribute("src") !== src) { img.style.display = "none"; note("loading image..."); img.src = src; }
      tip.style.display = "block"; place();
    });
    gd.on("plotly_unhover", function () { tip.style.display = "none"; });
  }).catch(function () {
    box.textContent = "plotly.js could not be loaded: the image server is not running and there is no " +
                      "internet connection. Run the cell 'Image preview server' and then this cell again.";
  });
})();
</script>
"""


def _tooltip_text(row: pd.Series, group: str) -> str:
    """HTML of a tooltip: the group label in bold, a small gap, then the values (the highest in bold)."""
    import html

    top = row.idxmax()
    lines = [f"<b>{html.escape(c)}: {v:.2f}</b>" if c == top else f"{html.escape(c)}: {v:.2f}"
             for c, v in row.items()]
    return f"<b>{html.escape(str(group))}</b><div style='height:5px'></div>" + "<br>".join(lines)


def plot_embedding(coords: dict[str, pd.DataFrame], datasets: dict[str, pd.DataFrame], cols: list[str],
                   groups: pd.Series, colors: dict, axis_titles: tuple[str, str] = ("", ""),
                   shared_axes: bool = True, ncols: int = 3, image_server: str | None = None,
                   title: str | None = None):
    """Interactive 2D scatter plot (plotly), one panel per data set, points colored by `groups`.

    coords: {name: data frame with two columns (x, y), index = images}, e.g. from `pca_projection`, t-SNE or
    UMAP; datasets: {name: data frame with `cols`}, the values shown in the tooltip of that panel.
    groups: a label per image (e.g. the target emotion), used for the colors ({label: color}) and shown in
    bold in the tooltip. shared_axes=True: the same axis ranges in every panel (only meaningful when the
    coordinates are on the same axes, e.g. projected onto one reference).
    image_server: base URL from `start_image_server` -> the tooltip also shows the image; None -> a plain
    plotly tooltip without the image.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    names = list(coords)
    nrows = int(np.ceil(len(names) / ncols))
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=names,
                        horizontal_spacing=0.06, vertical_spacing=0.12)
    for k, name in enumerate(names):
        xy, values = coords[name], datasets[name][cols]
        row, col = k // ncols + 1, k % ncols + 1
        for label, color in colors.items():
            idx = groups.index[groups == label].intersection(xy.index)
            tips = [_tooltip_text(values.loc[i], label) for i in idx]
            fig.add_trace(go.Scattergl(
                x=xy.loc[idx].iloc[:, 0], y=xy.loc[idx].iloc[:, 1], mode="markers", name=label,
                legendgroup=label, showlegend=(k == 0),
                marker=dict(size=6, color=color, opacity=0.85, line=dict(width=0.5, color="white")),
                customdata=np.column_stack([idx.astype(str), tips]),
                hovertemplate="%{customdata[1]}<extra></extra>"), row=row, col=col)
        fig.update_xaxes(title_text=axis_titles[0], row=row, col=col)
        fig.update_yaxes(title_text=axis_titles[1], row=row, col=col)
    if shared_axes:
        stacked = pd.concat(coords.values())
        pad = 0.03 * (stacked.max() - stacked.min())
        fig.update_xaxes(range=[stacked.iloc[:, 0].min() - pad.iloc[0], stacked.iloc[:, 0].max() + pad.iloc[0]])
        fig.update_yaxes(range=[stacked.iloc[:, 1].min() - pad.iloc[1], stacked.iloc[:, 1].max() + pad.iloc[1]])
    fig.update_layout(height=430 * nrows, width=380 * ncols + 160, template="simple_white", title=title,
                      legend=dict(title="Target emotion", itemsizing="constant"), margin=dict(t=60, b=40))
    if image_server is None:
        fig.show()
        return
    show_with_image_tooltip(fig, image_server)


def show_with_image_tooltip(fig, image_server: str):
    """Show a plotly figure whose tooltip is the image of the point and an HTML text.

    Every trace needs customdata with two columns: [image file name, tooltip HTML]; the image is loaded from
    `image_server` (base URL from `start_image_server`). Used by `plot_embedding`; usable for any plotly figure.
    """
    import json
    import uuid

    from IPython.display import HTML, display
    from plotly.offline import get_plotlyjs_version

    fig.update_traces(hoverinfo="none", hovertemplate=None)  # the custom tooltip replaces plotly's
    cdn = f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"  # used when the server is not running
    html_out = (_TOOLTIP_HTML.replace("__UID__", f"img-plot-{uuid.uuid4().hex}")
                .replace("__FIG__", fig.to_json().replace("</", "<\\/"))
                .replace("__BASE__", json.dumps(image_server)).replace("__CDN__", json.dumps(cdn))
                .replace("__THUMB__", "320").replace("__BOX__", "332"))
    display(HTML(html_out))
