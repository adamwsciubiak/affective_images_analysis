"""
Funkcje do analizy ocen emocji zdjęć (używane w test.ipynb).

- opis danych:          describe_cols, describe_data, describe_missing, get_image_family
- duplikaty zdjęć:      find_duplicate_images, deduplicate_images
- skalowanie:           normalize_data
- wykresy:              plot_distributions, plot_correlation
- korelacje:            find_correlations
- podgląd zdjęć:        parametr images=<folder ze zdjęciami> w wykresach PCA / UMAP / t-SNE
                        (plot_pca_2d, plot_pca_3d, plot_embedding, plot_embedding_pairs,
                        plot_gmm_membership, plot_assignment_instability)
- PCA:                  run_pca, plot_eigenvalues, plot_pca_2d, plot_pca_3d
- UMAP / t-SNE:         run_embedding, plot_embedding
- tendencja do skupień: run_vat, plot_vat_ivat, null_comparison, plot_null_comparison,
                        summarize_null_comparison
- kolory skupisk:       cluster_color, cluster_colors, align_labels
- klasteryzacja:        run_clustering, cluster_grid, plot_cluster_metrics, gmm_bic,
                        compare_clusterings, cluster_crosstab, plot_cluster_profiles
- dobór parametrów:     plot_k_diagnostics, plot_clustree, plot_dendrograms, plot_k_distance,
                        plot_optics_reachability, plot_hdbscan_condensed_tree
- zgodność podziałów:   partition_agreement, plot_agreement_matrices, plot_partition_agreement
- struktura i jakość:   embed_2d, plot_embedding_pairs, plot_silhouettes, plot_gmm_membership,
                        plot_distance_heatmaps
- porównanie podziałów: plot_contingency, plot_alluvial, plot_cluster_sizes
- profilowanie:         profile_table, cluster_vs_rest, plot_top_features,
                        plot_cluster_fingerprints, plot_heldout_profiles, cluster_tests
- stabilność/konsensus: bootstrap_stability, seed_stability, cluster_stability, plot_stability,
                        plot_cluster_stability_bars, coassociation, consensus_clustering,
                        plot_coassociation, core_structure, assignment_instability,
                        image_stability, emotion_stability, plot_assignment_instability
- wymiary bipolarne:    check_bipolarity, make_bipolar, plot_pole_pairs, plot_dims
"""
import hashlib
import html
import io
import json
import re
import threading
import uuid
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from string import Template
from types import SimpleNamespace
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly
import plotly.express as px
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs_version
from plotly.subplots import make_subplots
from IPython.display import HTML, display
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, OPTICS, HDBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (silhouette_score, silhouette_samples, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score, adjusted_mutual_info_score)

SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
CORR_NAMES = {"spearman": "Spearmana", "pearson": "Pearsona", "kendall": "Kendalla"}


# ---------------------------------------------------------------------------
# Opis danych
# ---------------------------------------------------------------------------

def _resolve_cols(data, cols):
    # pomocnicza (używana przez pozostałe funkcje): domyślnie wszystkie kolumny liczbowe
    return list(cols) if cols is not None else data.select_dtypes("number").columns.tolist()


def describe_cols(data):
    """Wszystkie kolumny `data` i ich typy danych (+ liczba kolumn każdego typu)."""
    types = data.dtypes.astype(str)
    print("Liczba kolumn wg typu:")
    print(types.value_counts().to_string())
    return types.rename_axis("kolumna").to_frame("dtype")


def describe_data(data, cols=None):
    """Typ, min, max, średnia i odchylenie dla każdej kolumny."""
    cols = _resolve_cols(data, cols)
    return pd.DataFrame({
        "dtype": data[cols].dtypes,
        "min": data[cols].min(),
        "max": data[cols].max(),
        "mean": data[cols].mean(),
        "std": data[cols].std(),
    })


def describe_missing(data, cols=None):
    """Liczba i procent braków w każdej kolumnie."""
    cols = _resolve_cols(data, cols)
    missing = pd.DataFrame({
        "braki": data[cols].isna().sum(),
        # średnia z maski True/False = odsetek braków
        "procent": (data[cols].isna().mean() * 100).round(2),
    }).sort_values("braki", ascending=False)
    print(f"Łącznie braków: {int(missing['braki'].sum())}")
    return missing


def get_image_family(index):
    """
    "Rodzina" zdjęcia = oryginał + jego wersje AI, np. 2190.jpg, 2190_midj.jpg,
    2190_midj_af.jpg, 2190_ai_age1.jpg -> "2190".

    Zdjęcia z jednej rodziny mają bardzo podobne oceny, więc nie są niezależnymi
    obserwacjami (ważne dla p-wartości i analizy skupień).
    """
    names = pd.Series(index, index=index).str.replace(r"\.jpg$", "", regex=True)
    # obcinamy wszystko od "_midj" / "_ai" (z ewentualnym dalszym sufiksem: _af, _age1, ...)
    return names.str.replace(r"_(midj|ai)(_.*)?$", "", regex=True).rename("family")


# ---------------------------------------------------------------------------
# Duplikaty zdjęć
#
# Część plików w folderze ze zdjęciami to te same zdjęcia pod różnymi nazwami (np. wersje
# _ai_age2 / _midj_euna, które są kopią _midj). Ich oceny to oceny jednego bodźca, więc
# przed analizą łączymy je w jeden wiersz (deduplicate_images).
# ---------------------------------------------------------------------------

def _dhash(path, size=8):
    # skrót percepcyjny: zdjęcie w skali szarości (size+1)×size -> size² bitów "czy piksel
    # jest jaśniejszy od sąsiada z prawej"; odporny na zmianę rozdzielczości i kompresji
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((size + 1, size), Image.LANCZOS), dtype=float)
    return (a[:, 1:] > a[:, :-1]).ravel()


def find_duplicate_images(names, images, method="dhash", max_dhash=5):
    """
    Grupy identycznych zdjęć wśród plików `names` z folderu `images`.

    method: "dhash" - zdjęcia wizualnie identyczne: grupy łączone parami o odległości dHash
                      <= max_dhash (A ≈ B i B ≈ C -> jedna grupa A, B, C; jak w sekcji 3
                      missing_and_duplicate_images.ipynb);
            "md5"   - tylko pliki identyczne bajt w bajt.
    Nazwy, których nie ma w folderze, są pomijane (nie da się ich porównać).
    Zwraca listę grup (posortowane listy nazw, każda grupa >= 2 zdjęć) i Series MD5 plików.
    """
    from scipy.sparse.csgraph import connected_components
    root = Path(images)
    files = sorted(n for n in names if (root / n).is_file())
    md5 = pd.Series({f: hashlib.md5((root / f).read_bytes()).hexdigest() for f in files})
    if method == "md5":
        same = md5.to_numpy()[:, None] == md5.to_numpy()[None, :]
    elif method == "dhash":
        H = np.array([_dhash(root / f) for f in files])
        same = (H[:, None, :] != H[None, :, :]).sum(axis=2) <= max_dhash
    else:
        raise ValueError(f"Nieznana metoda: {method} (dostępne: 'dhash', 'md5')")
    _, comp = connected_components(same, directed=False)
    groups = [sorted(g) for g in pd.Series(files).groupby(comp).agg(list) if len(g) > 1]
    return groups, md5


def _letters(s):
    # tylko małe litery: "attachmentlove_new_7" i "attachment_love" -> porównywalne
    return re.sub(r"[^a-z]", "", s.lower())


def _merge_rows(sub, rep):
    """
    Jeden wiersz z kilku wierszy tego samego zdjęcia (oceny od różnych osób):
    n - suma; *_mean i pozostałe kolumny float - średnia ważona liczbą ocen n;
    *_std - SD łączne (pooled) wszystkich ocen; reszta (flagi, teksty) - z wiersza `rep`.
    """
    n = sub["n"].astype(float)
    out = sub.loc[rep].copy()
    out["n"] = sub["n"].sum()

    def wmean(col):
        ok = sub[col].notna()
        return np.average(sub.loc[ok, col], weights=n[ok]) if ok.any() else np.nan

    for col in sub.columns:
        if col == "n" or not pd.api.types.is_float_dtype(sub[col]):
            continue
        mean_col = col[:-len("_std")] + "_mean"
        if col.endswith("_std") and mean_col in sub.columns:
            # wariancja wszystkich ocen = (wariancja wewnątrz zdjęć + różnice średnich) / (N − 1)
            ok = sub[col].notna() & sub[mean_col].notna()
            if not ok.any():
                out[col] = np.nan
                continue
            m, s, k = sub.loc[ok, mean_col], sub.loc[ok, col], n[ok]
            M = np.average(m, weights=k)
            out[col] = np.sqrt((((k - 1) * s ** 2).sum() + (k * (m - M) ** 2).sum()) / (k.sum() - 1))
        else:
            out[col] = wmean(col)
    return out


def deduplicate_images(data, images, emotion_col="target_emotion", method="dhash", max_dhash=5,
                       manual=None, verbose=True):
    """
    Łączy wiersze `data` (indeks = nazwy zdjęć) będące tym samym zdjęciem (find_duplicate_images)
    w jeden wiersz: oceny łączone przez _merge_rows, nazwa wiersza = najkrótsza nazwa zdjęcia
    z wybraną emocją docelową.

    Emocja docelowa grupy (gdy zdjęcia z grupy mają różne):
      1. większość - emocja najczęstsza w grupie (np. 2 z 3 zdjęć = disgust -> disgust);
      2. nazwa pliku - przy remisie: ta z remisujących emocji, której nazwa występuje w nazwach
         plików grupy (np. "attachmentlove_new_7_..." -> attachment_love);
      3. ręcznie - manual = {nazwa dowolnego zdjęcia z grupy: emocja}; ma pierwszeństwo przed
         1. i 2. Remis nierozstrzygnięty nazwą i bez wpisu w `manual` -> błąd z listą grup.

    Zwraca obiekt z polami: data (po deduplikacji), groups (raport: jedna grupa = wiersz),
    n_removed (ile wierszy ubyło).
    """
    manual = manual or {}
    groups, md5 = find_duplicate_images(data.index, images, method=method, max_dhash=max_dhash)

    merged, report, unresolved = {}, [], []
    for files in groups:
        sub = data.loc[files]
        counts = sub[emotion_col].value_counts()
        top = counts.index[counts == counts.max()].tolist()
        named = [e for e in top if any(_letters(e) in _letters(Path(f).stem) for f in files)]
        chosen = next((manual[f] for f in files if f in manual), None)
        if chosen is not None:
            how = "ręcznie"
        elif len(top) == 1:
            chosen, how = top[0], "jedna emocja" if len(counts) == 1 else "większość"
        elif len(named) == 1:
            chosen, how = named[0], "nazwa pliku"
        else:
            unresolved.append((files, top))
            continue
        # zostaje najkrótsza nazwa spośród zdjęć z wybraną emocją (zwykle "bazowa" wersja)
        candidates = [f for f in files if sub.at[f, emotion_col] == chosen] or files
        rep = min(candidates, key=lambda f: (len(f), f))
        row = _merge_rows(sub, rep)
        row[emotion_col] = chosen
        merged[rep] = row
        report.append({
            "zdjęcie (zostaje)": rep,
            "połączone zdjęcia": files,
            "n zdjęć": len(files),
            "emocje przed": ", ".join(f"{f}: {sub.at[f, emotion_col]}" for f in files),
            "wybrana emocja": chosen,
            "sposób wyboru": how,
            "identyczne bajty": md5[files].nunique() == 1,
        })

    if unresolved:
        lines = "\n".join(f"  {files} -> do wyboru: {top}" for files, top in unresolved)
        raise ValueError(
            "Nie da się automatycznie wybrać emocji docelowej (remis, nazwa pliku nie "
            f"rozstrzyga) dla grup:\n{lines}\nPodaj wybór w manual, np. "
            f"manual={{{unresolved[0][0][0]!r}: {unresolved[0][1][0]!r}}}.")

    dropped = {f for g in groups for f in g}
    out = pd.concat([data.drop(index=list(dropped)), pd.DataFrame(merged.values(), index=merged.keys())])
    # kolejność wierszy jak w `data`, typy kolumn bez zmian (concat wierszy z Series daje object)
    out = out.loc[[i for i in data.index if i in out.index]].astype(data.dtypes.to_dict())
    out.index.name = data.index.name

    report = pd.DataFrame(report)
    n_removed = len(data) - len(out)
    if verbose:
        n_missing = sum(not (Path(images) / n).is_file() for n in data.index)
        print(f"Grup duplikatów ({method}): {len(groups)}, zdjęć w nich: {len(dropped)} "
              f"-> {len(groups)} wierszy (usunięto {n_removed})")
        print(f"Zdjęć: {len(data)} -> {len(out)}"
              + (f" ({n_missing} zdjęć bez pliku w folderze nie porównano - zostają bez zmian)"
                 if n_missing else ""))
        if len(report):
            print("Sposób wyboru emocji docelowej:",
                  report["sposób wyboru"].value_counts().to_dict())
    return SimpleNamespace(data=out, groups=report, n_removed=n_removed)


# ---------------------------------------------------------------------------
# Skalowanie
# ---------------------------------------------------------------------------

def normalize_data(data, cols=None, scaling="standard", return_scaler=False):
    """
    Skalowanie kolumn `cols` (domyślnie wszystkich liczbowych).

    scaling: "standard" (z-score), "minmax" (zakres 0–1), "robust" (mediana / IQR)
             albo dowolny obiekt z fit_transform, np. StandardScaler(with_std=False).
    Pozostałe kolumny zostają bez zmian. Braki (NaN) są pomijane przy dopasowaniu
    scalera i zostają NaN w wyniku.

    Zwraca kopię `data` (oraz dopasowany scaler, gdy return_scaler=True).
    """
    cols = _resolve_cols(data, cols)
    # nazwa -> nowy scaler z SCALERS; gotowy obiekt scalera -> używany bez zmian
    scaler = SCALERS[scaling]() if isinstance(scaling, str) else scaling

    out = data.copy()
    # scaler zwraca ndarray -> opakowujemy w DataFrame, żeby zachować indeks i nazwy kolumn
    # (przypisanie DataFrame podmienia kolumny, więc np. int poprawnie zmienia się na float)
    out[cols] = pd.DataFrame(scaler.fit_transform(data[cols]), index=data.index, columns=cols)
    return (out, scaler) if return_scaler else out


# ---------------------------------------------------------------------------
# Wykresy rozkładów i korelacji
# ---------------------------------------------------------------------------

def plot_distributions(data, cols=None, ncols=3, bins=30, kde=True, stat="density",
                       sharex=False, sharey=True, colors=None, title=None):
    """Histogram (+ KDE) dla każdej kolumny. colors: {kolumna: kolor}."""
    cols = _resolve_cols(data, cols)
    nrows = int(np.ceil(len(cols) / ncols))

    # squeeze=False -> axes zawsze 2D (także przy 1 wierszu), flatten -> płaska lista osi
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows),
                             squeeze=False, sharex=sharex, sharey=sharey)
    axes = axes.flatten()

    for ax, col in zip(axes, cols):
        color = colors.get(col) if colors else None
        sns.histplot(data[col], kde=kde, stat=stat, bins=bins, color=color, ax=ax)
        ax.set_title(col)
        ax.set_xlabel("")

    # siatka może mieć więcej pól niż kolumn -> ukrywamy puste wykresy
    for ax in axes[len(cols):]:
        ax.set_visible(False)

    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def plot_correlation(data, cols=None, method="spearman", annot=True, fmt=".2f",
                     cmap="coolwarm", figsize=None, title=None):
    """Heatmapa macierzy korelacji (spearman / pearson / kendall). Zwraca macierz."""
    cols = _resolve_cols(data, cols)
    corr = data[cols].corr(method=method)

    # rozmiar rośnie z liczbą kolumn, z minimalnym rozmiarem dla małych macierzy
    n = len(cols)
    if figsize is None:
        figsize = (max(4, 1 + 0.6 * n), max(3.5, 0.8 + 0.5 * n))

    plt.figure(figsize=figsize)
    # vmin/vmax = ±1 -> kolory porównywalne między wykresami, 0 zawsze w środku skali
    sns.heatmap(corr, annot=annot, fmt=fmt, cmap=cmap, vmin=-1, vmax=1,
                square=True, cbar_kws={"shrink": 0.8})
    plt.title(title or f"Macierz korelacji {CORR_NAMES.get(method, method)}")
    plt.tight_layout()
    plt.show()
    return corr


# ---------------------------------------------------------------------------
# Korelacje z istotnością
# ---------------------------------------------------------------------------

CORR_TESTS = {"spearman": stats.spearmanr, "pearson": stats.pearsonr, "kendall": stats.kendalltau}


def _adjust_pvalues(p, method):
    """Korekta p-wartości na wielokrotne porównania: "holm", "bonferroni", "fdr_bh" albo None."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    if method is None or m == 0:
        return p

    # sortujemy rosnąco, korygujemy, a na końcu wracamy do pierwotnej kolejności
    order = np.argsort(p)
    ranked = p[order]
    if method == "bonferroni":
        adj = ranked * m
    elif method == "holm":
        # k-ta najmniejsza p (k od 0) mnożona przez (m − k); maximum.accumulate pilnuje,
        # żeby skorygowane p nie malały (procedura krokowa "w dół")
        adj = np.maximum.accumulate((m - np.arange(m)) * ranked)
    elif method == "fdr_bh":
        # Benjamini-Hochberg: p · m / ranga; minimum liczone od końca -> monotoniczność
        adj = ranked * m / np.arange(1, m + 1)
        adj = np.minimum.accumulate(adj[::-1])[::-1]
    else:
        raise ValueError(f"Nieznana korekta: {method}")

    out = np.empty(m)
    out[order] = np.minimum(adj, 1)
    return out


def _corr_ci(r, n, method, level=0.95):
    """
    Przedział ufności dla r przez transformację Fishera z = atanh(r).

    Błąd standardowy z: pearson 1/√(n−3); spearman √((1 + r²/2)/(n−3)) (Bonett & Wright, 2000);
    kendall √(0.437/(n−4)) (Fieller i in., 1957).
    """
    se = {"pearson": np.sqrt(1 / (n - 3)),
          "spearman": np.sqrt((1 + r ** 2 / 2) / (n - 3)),
          "kendall": np.sqrt(0.437 / (n - 4))}[method]
    z_crit = stats.norm.ppf(0.5 + level / 2)  # 1.96 dla 95%
    # clip -> atanh(±1) = ±inf; po tanh i tak wraca ±1
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    return np.tanh(z - z_crit * se), np.tanh(z + z_crit * se)


def find_correlations(data, cols=None, method="spearman", threshold=0.5, p_adjust="holm",
                      alpha=0.05, ci_level=0.95):
    """
    Korelacje wszystkich par kolumn; zwraca pary z |r| >= threshold (oba kierunki: + i −).

    method: "spearman" / "pearson" / "kendall".
    p_adjust: korekta na wielokrotne porównania - "holm" (domyślnie), "bonferroni",
              "fdr_bh" (Benjamini-Hochberg) albo None. Liczona na WSZYSTKICH testowanych
              parach, nie tylko na tych powyżej progu.
    alpha: poziom istotności dla kolumny "istotna".
    threshold=0 -> wszystkie pary.

    Kolumny wyniku: zmienna 1, zmienna 2, n, r, przedział ufności, p, p skorygowane, istotna.
    W pracy raportuje się zwykle: r, przedział ufności, n (albo df = n − 2) i p
    (przy wielu testach - skorygowane, z nazwą korekty), np. ρ(941) = 0.88, 95% CI [0.86, 0.89], p < .001.
    """
    cols = _resolve_cols(data, cols)
    test = CORR_TESTS[method]

    rows = []
    # combinations -> każda para raz, bez par (a, a) i bez powtórzeń (a, b) / (b, a)
    for a, b in combinations(cols, 2):
        # braki usuwane osobno dla każdej pary (pairwise), więc n może się różnić między parami
        sub = data[[a, b]].dropna()
        n = len(sub)
        r, p = test(sub[a], sub[b])
        lo, hi = _corr_ci(r, n, method, ci_level)
        rows.append({"zmienna 1": a, "zmienna 2": b, "n": n, "r": r,
                     "CI low": lo, "CI high": hi, "p": p})
    res = pd.DataFrame(rows)

    # korekta PRZED filtrowaniem: liczba testów = liczba wszystkich par
    res["p skorygowane"] = _adjust_pvalues(res["p"], p_adjust)
    res["istotna"] = res["p skorygowane"] < alpha
    # zapis do pracy (APA): bez zera wiodącego, bardzo małe p jako "< .001"
    # (przy silnych korelacjach i n ~ 1000 p bywa mniejsze niż precyzja float, czyli 0.0)
    res["p (raport)"] = res["p skorygowane"].map(
        lambda v: "< .001" if v < 0.001 else f"{v:.3f}".lstrip("0"))

    print(f"Testowanych par: {len(res)}, korekta: {p_adjust or 'brak'}, "
          f"|r| >= {threshold}: {int((res['r'].abs() >= threshold).sum())}")

    # filtr po wartości bezwzględnej i sortowanie od najsilniejszych
    res = res[res["r"].abs() >= threshold]
    return res.sort_values("r", key=abs, ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Podgląd zdjęć na wykresach (PCA / UMAP / t-SNE)
#
# Każdy punkt wykresu ma w customdata [nazwa zdjęcia, opis HTML], więc po najechaniu
# kursorem zawsze widać jego szczegóły. Bez `images` opis pokazuje zwykły tooltip plotly.
# Z images=<folder ze zdjęciami> wykres jest wyświetlany jako HTML z własnym tooltipem:
# miniatura zdjęcia + ten sam opis. Miniatury serwuje lokalny serwer HTTP w wątku kernela,
# więc nie trafiają do notebooka (plik nie rośnie); po restarcie kernela miniatury wracają
# po ponownym uruchomieniu dowolnej komórki z takim wykresem.
# ---------------------------------------------------------------------------

THUMB_SIZE = 320  # dłuższy bok miniatury w tooltipie [px]
HOVER_TEMPLATE = "%{customdata[1]}<extra></extra>"

# {folder ze zdjęciami: adres serwera}; globals().get -> słownik przetrwa %autoreload
# (reload wykonuje moduł ponownie w tym samym globals), więc serwer nie startuje drugi raz
_IMAGE_SERVERS = globals().get("_IMAGE_SERVERS", {})


def _fmt_value(v):
    # wartość do tooltipa: liczby niecałkowite z 2 miejscami po przecinku, braki jako "–"
    if pd.api.types.is_scalar(v) and pd.isna(v):
        return "–"
    if isinstance(v, (float, np.floating)):
        return f"{v:.2f}"
    return html.escape(str(v))


def _hover_info(df, cols):
    """
    customdata punktów: tablica (wiersze `df` × 2) = [nazwa zdjęcia (indeks), opis HTML].
    Opis = pogrubiona nazwa + "kolumna: wartość" dla kolejnych `cols`.
    """
    names = df.index.astype(str)
    tips = pd.Series([f"<b>{html.escape(n)}</b>" for n in names], index=df.index)
    for c in cols:
        # kolumny całkowite (też Int64 z brakami) bez miejsc po przecinku
        s = df[c].astype(object) if pd.api.types.is_integer_dtype(df[c]) else df[c]
        tips += f"<br>{html.escape(str(c))}: " + s.map(_fmt_value)
    return np.column_stack([names, tips])


def _thumbnail(path, size):
    # miniatura JPEG (dłuższy bok `size`); exif_transpose -> zdjęcia z telefonu nie leżą bokiem
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


class _ImageServer(ThreadingHTTPServer):
    daemon_threads = True
    # bez SO_REUSEADDR: na Windows pozwala dwóm kernelom zająć ten sam port
    allow_reuse_address = False


def _image_server(images, thumb_size=THUMB_SIZE):
    """
    Uruchamia (raz na folder) lokalny serwer HTTP: /img/<nazwa> -> miniatura zdjęcia
    z folderu `images` (nazwa pliku, np. "0147_midj.jpg", albo sama nazwa bez rozszerzenia),
    /plotly.min.js -> plotly.js z pakietu plotly (działa bez internetu).
    Zwraca adres serwera, np. "http://127.0.0.1:23456".
    """
    root = Path(images).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Nie ma folderu ze zdjęciami: {root}")
    if root in _IMAGE_SERVERS:
        return _IMAGE_SERVERS[root]

    plotly_js = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    files, thumbs = {}, {}

    def find(name):
        # serwujemy tylko pliki leżące w `root` (nazwa z adresu nie jest ścieżką);
        # nieznana nazwa -> ponowne przejrzenie folderu (mogły dojść nowe zdjęcia)
        if name not in files:
            for p in root.iterdir():
                if p.is_file():
                    files[p.name] = p
                    files.setdefault(p.stem, p)
        return files.get(name)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            try:
                if path == "/plotly.min.js":
                    body, ctype = plotly_js.read_bytes(), "text/javascript"
                elif path.startswith("/img/") and (file := find(path[5:])) is not None:
                    if file not in thumbs:
                        thumbs[file] = _thumbnail(file, thumb_size)
                    body, ctype = thumbs[file], "image/jpeg"
                else:
                    raise FileNotFoundError(path)
            except OSError:  # brak pliku albo plik, którego PIL nie umie otworzyć
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass  # bez wpisu o każdym żądaniu w wyjściu komórek

    # stały port dla folderu: po restarcie kernela ten sam adres, więc wcześniejsze wykresy
    # w notebooku znów mają miniatury; port zajęty (np. przez drugi notebook) -> dowolny wolny
    port = 20000 + zlib.crc32(str(root).encode()) % 20000
    try:
        server = _ImageServer(("127.0.0.1", port), Handler)
    except OSError:
        server = _ImageServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _IMAGE_SERVERS[root] = f"http://127.0.0.1:{server.server_address[1]}"
    return _IMAGE_SERVERS[root]


# Wykres + własny tooltip (miniatura zdjęcia nad opisem punktu). plotly.js wczytywany raz
# na notebook: z serwera zdjęć, a gdy kernel nie działa - z CDN. Przy require.js (klasyczny
# Jupyter) plotly.js nie ustawiłby window.Plotly, więc na czas wczytania ukrywamy `define`.
_TOOLTIP_HTML = Template("""
<div id="$uid" style="position:relative; display:inline-block">
  <div class="plot"></div>
  <div class="tip" style="position:absolute; display:none; z-index:1000; pointer-events:none;
       background:#fff; color:#222; border:1px solid #aaa; border-radius:4px; padding:6px;
       font:12px/1.4 sans-serif; box-shadow:0 2px 8px rgba(0,0,0,.3); max-width:${box}px">
    <img style="display:none; max-width:${thumb}px; max-height:${thumb}px; margin-bottom:4px">
    <div class="msg" style="display:none; color:#888; font-style:italic; margin-bottom:4px"></div>
    <div class="txt"></div>
  </div>
</div>
<script>
(function () {
  var root = document.getElementById("$uid"), box = root.querySelector(".plot");
  var tip = root.querySelector(".tip"), img = tip.querySelector("img");
  var msg = tip.querySelector(".msg"), txt = tip.querySelector(".txt");
  var fig = $fig, base = $base, mouse = {x: 0, y: 0};

  function load(src) {
    return new Promise(function (ok, fail) {
      var s = document.createElement("script");
      s.src = src; s.onload = ok; s.onerror = fail;
      document.head.appendChild(s);
    });
  }
  if (!window._plotlyReady) {
    window._plotlyReady = window.Plotly ? Promise.resolve() : (function () {
      var amd = window.define;
      window.define = undefined;
      return load(base + "/plotly.min.js")
        .catch(function () { return load($cdn); })
        .finally(function () { window.define = amd; })
        .catch(function (e) { window._plotlyReady = null; throw e; });
    })();
  }

  function place() {
    // przy kursorze, ale w granicach wykresu (komórka wyjścia może ucinać to, co wystaje)
    var r = root.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
    var x = mouse.x - r.left + 16, y = mouse.y - r.top + 16;
    if (x + w > r.width) x = mouse.x - r.left - w - 16;
    if (y + h > r.height) y = r.height - h;
    tip.style.left = Math.max(0, x) + "px";
    tip.style.top = Math.max(0, y) + "px";
  }
  function note(text) {
    msg.textContent = text;
    msg.style.display = text ? "block" : "none";
  }
  img.onload = function () { img.style.display = "block"; note(""); place(); };
  img.onerror = function () { img.style.display = "none"; note("brak pliku zdjęcia"); place(); };

  window._plotlyReady.then(function () {
    return Plotly.newPlot(box, fig.data, fig.layout, {responsive: true});
  }).then(function (gd) {
    gd.addEventListener("mousemove", function (e) {
      mouse = {x: e.clientX, y: e.clientY};
      if (tip.style.display === "block") place();
    });
    gd.on("plotly_hover", function (e) {
      var p = e.points[0];
      var cd = p.customdata !== undefined ? p.customdata : (p.data.customdata || [])[p.pointNumber];
      if (!cd) { tip.style.display = "none"; return; }  // element bez zdjęcia (np. słupek)
      txt.innerHTML = cd[1];
      var src = base + "/img/" + encodeURIComponent(cd[0]);
      if (img.getAttribute("src") !== src) {
        img.style.display = "none";
        note("wczytywanie zdjęcia...");
        img.src = src;
      }
      tip.style.display = "block";
      place();
    });
    gd.on("plotly_unhover", function () { tip.style.display = "none"; });
  }).catch(function () {
    box.textContent = "Nie udało się wczytać plotly.js (kernel nie działa, brak internetu) - " +
                      "uruchom komórkę ponownie.";
  });
})();
</script>
""")


def _show(fig, images=None):
    """
    Wyświetla wykres plotly. images=None -> zwykły fig.show() (szczegóły w tooltipie plotly);
    folder ze zdjęciami -> HTML z tooltipem zawierającym też miniaturę zdjęcia.
    Punkty ze zdjęciem = ślady z customdata z _hover_info; pozostałe ślady (np. słupki
    podsumowań) zachowują zwykły tooltip.
    """
    if images is None:
        fig.show()
        return
    base = _image_server(images)
    # kopia: wykres zwracany przez funkcje rysujące zachowuje zwykły tooltip;
    # hoverinfo="none" ukrywa tooltip plotly, ale zdarzenia hover dalej działają
    fig = go.Figure(fig)
    fig.for_each_trace(lambda t: t.update(hoverinfo="none", hovertemplate=None),
                       selector=lambda t: t.customdata is not None)
    display(HTML(_TOOLTIP_HTML.substitute(
        uid=f"img-plot-{uuid.uuid4().hex}",
        # "</" w JSON zamknęłoby znacznik <script>
        fig=fig.to_json().replace("</", "<\\/"),
        base=json.dumps(base),
        cdn=json.dumps(f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"),
        thumb=THUMB_SIZE, box=THUMB_SIZE + 12)))


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------

def _prepare_X(data, cols):
    # PCA / UMAP / t-SNE nie przyjmują NaN -> usuwamy wiersze z brakami
    # (indeks zostaje, żeby potem dołączyć meta_cols)
    X = data[cols].dropna()
    if len(X) < len(data):
        print(f"Pominięto {len(data) - len(X)} wierszy z brakami.")
    return X


def _attach_meta(scores, data, meta_cols):
    # dołącza kolumny opisowe (np. target_emotion) tylko dla wierszy, które przeszły dropna
    if meta_cols is None:
        return scores
    meta_cols = [meta_cols] if isinstance(meta_cols, str) else list(meta_cols)
    return scores.join(data.loc[scores.index, meta_cols])


def run_pca(data, cols, meta_cols=None, n_components=3, verbose=True):
    """
    PCA na kolumnach `cols` (bez skalowania - jeśli potrzebne, najpierw normalize_data).

    meta_cols: kolumny z `data` dołączane do wyników (do kolorowania / hovera).
    n_components: liczba składowych albo ułamek wariancji (np. 0.9).

    Zwraca obiekt z polami: scores, loadings, explained, eigenvalues, pca,
    X (dane wejściowe jako ndarray), features (to samo jako DataFrame z indeksem).
    """
    X = _prepare_X(data, cols)
    X_in = X.to_numpy()

    pca = PCA(n_components=n_components)
    Z = pca.fit_transform(X_in)
    # przy n_components jako ułamku wariancji liczba PC wychodzi dopiero po dopasowaniu
    pcs = [f"PC{i + 1}" for i in range(Z.shape[1])]

    scores = _attach_meta(pd.DataFrame(Z, columns=pcs, index=X.index), data, meta_cols)

    # components_ ma kształt (PC × zmienne) -> transpozycja: wiersze = zmienne, kolumny = PC
    loadings = pd.DataFrame(pca.components_.T, index=list(cols), columns=pcs)
    explained = pd.Series(pca.explained_variance_ratio_, index=pcs)
    eigenvalues = pd.Series(pca.explained_variance_, index=pcs)

    if verbose:
        print("Wartości własne:", np.round(eigenvalues.values, 3))
        print("Wyjaśniona wariancja:", np.round(explained.values, 3))
        print(f"Suma ({len(pcs)} PC):", round(explained.sum(), 3))

    return SimpleNamespace(scores=scores, loadings=loadings, explained=explained,
                           eigenvalues=eigenvalues, pca=pca, X=X_in, features=X)


def _is_standardized(X, tol=0.05):
    # dane po z-score: każda kolumna ma średnią ≈ 0 i wariancję ≈ 1
    return np.allclose(X.mean(axis=0), 0, atol=tol) and np.allclose(X.var(axis=0), 1, atol=tol)


def plot_eigenvalues(res, all_components=True, cumulative=True, kaiser=None,
                     color="#4C72B0", figsize=(8, 4.5), title="Wartości własne (scree plot)"):
    """
    Scree plot: wartości własne kolejnych składowych (+ skumulowana wariancja).

    all_components: True = wszystkie składowe (PCA liczone ponownie na tych samych
                    danych), False = tylko te z run_pca.
    kaiser: linia λ = 1 (kryterium Kaisera); None = tylko gdy dane są standaryzowane.
    """
    pca = PCA().fit(res.X) if all_components else res.pca
    eig = pca.explained_variance_
    cum = np.cumsum(pca.explained_variance_ratio_)
    x = np.arange(1, len(eig) + 1)

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(x, eig, color=color, alpha=0.8, label="wartość własna")
    ax.plot(x, eig, "o-", color="black", lw=1)
    ax.set_xticks(x, [f"PC{i}" for i in x])
    ax.set_ylabel("wartość własna (λ)")

    # kryterium Kaisera ma sens tylko dla danych standaryzowanych (średnia wariancja = 1)
    if kaiser is None:
        kaiser = _is_standardized(res.X)
    if kaiser:
        ax.axhline(1, ls="--", color="red", lw=1, label="Kaiser (λ = 1)")

    handles, labels = ax.get_legend_handles_labels()
    if cumulative:
        # druga oś Y (prawa) w procentach; legendy obu osi łączymy w jedną
        ax2 = ax.twinx()
        ax2.plot(x, cum * 100, "s--", color="gray", label="skumulowana wariancja")
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("skumulowana wariancja [%]")
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2

    ax.legend(handles, labels, loc="center right")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()
    return pd.DataFrame({"eigenvalue": eig, "explained": pca.explained_variance_ratio_,
                         "cumulative": cum}, index=[f"PC{i}" for i in x])


def prepare_for_pca_plots(res, dims, color, colors, order, discrete, hover_cols, title,
                          opacity, marker_size, width, height, continuous_scale,
                          detailed_features=False, images=None):
    """
    Wspólna część plot_pca_2d / plot_pca_3d / plot_embedding: kolory, legenda, hover
    i wykres plotly. `res` = wynik run_pca albo run_embedding.
    """
    df_plot = res.scores

    feature_cols = []
    if detailed_features:
        # wartości cech, na których liczono PCA (te same wiersze co scores, łączone po indeksie);
        # pomijamy kolumny, które już są w scores (np. gdy cecha była też w meta_cols)
        features = res.features.drop(columns=res.scores.columns, errors="ignore")
        feature_cols = features.columns.tolist()
        df_plot = df_plot.join(features)

    # hover: nazwa zdjęcia (indeks), współrzędne, kolumna koloru, hover_cols i (przy
    # detailed_features) wartości cech; dict.fromkeys usuwa powtórzenia, zachowując kolejność
    hover = [c for c in dict.fromkeys([*dims, color, *(hover_cols or []), *feature_cols])
             if c is not None]
    info = _hover_info(df_plot, hover)
    df_plot = df_plot.reset_index(drop=True)
    df_plot["_image"], df_plot["_tip"] = info[:, 0], info[:, 1]

    kwargs = {}
    if color is not None:
        s = df_plot[color]
        if discrete is None:  # auto: liczby -> skala ciągła, reszta -> kategorie
            discrete = not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
        if discrete:
            # plotly traktuje liczby jako skalę ciągłą -> zamiana na tekst wymusza kategorie
            df_plot[color] = s.astype(str) if pd.api.types.is_numeric_dtype(s) else s
            # kolejność legendy: `order`, potem klucze `colors`; brakujące wartości na koniec
            order = list(order or (colors.keys() if colors else []))
            present = df_plot[color].dropna().unique().tolist()
            kwargs["category_orders"] = {color: [v for v in order if v in present] +
                                                [v for v in present if v not in order]}
            if colors:
                kwargs["color_discrete_map"] = colors
        else:
            kwargs["color_continuous_scale"] = continuous_scale

    # PCA: podpisy osi z % wyjaśnionej wariancji, np. "PC1 (74.4%)";
    # UMAP / t-SNE nie mają takiej miary -> same nazwy osi
    explained = getattr(res, "explained", None)
    labels = {d: f"{d} ({explained[d]:.1%})" for d in dims} if explained is not None else {}
    # 2 wymiary -> x, y; 3 wymiary -> x, y, z
    axes = dict(zip(["x", "y", "z"], dims))
    scatter = px.scatter_3d if len(dims) == 3 else px.scatter

    fig = scatter(df_plot, **axes, color=color, custom_data=["_image", "_tip"], labels=labels,
                  title=title, opacity=opacity, width=width, height=height, **kwargs)
    fig.update_traces(marker=dict(size=marker_size), hovertemplate=HOVER_TEMPLATE)
    _show(fig, images)
    return fig


def plot_pca_2d(res, dims=("PC1", "PC2"), color=None, colors=None, order=None,
                discrete=None, hover_cols=None, title="PCA 2D", opacity=0.7,
                marker_size=7, width=900, height=650, continuous_scale="Viridis",
                detailed_features=False, images=None):
    """
    Wykres PCA 2D z wyników run_pca.

    color: kolumna z res.scores do kolorowania (np. "target_emotion").
    colors: {wartość: kolor}; kolejność kluczy = kolejność w legendzie (o ile nie podano `order`).
    discrete: wymuszenie kategorii (True) / skali ciągłej (False); None = auto.
    detailed_features: True = w tooltipie także wartości wszystkich cech użytych w PCA
                       (takie, jakie trafiły do run_pca, czyli po ewentualnym skalowaniu).
    images: folder ze zdjęciami (np. "LAI-GAI/media/images") -> w tooltipie także miniatura
            zdjęcia (plik o nazwie z indeksu res.scores); None = sam opis punktu.
    """
    return prepare_for_pca_plots(res, dims, color, colors, order, discrete, hover_cols, title,
                                 opacity, marker_size, width, height, continuous_scale,
                                 detailed_features, images)


def plot_pca_3d(res, dims=("PC1", "PC2", "PC3"), color=None, colors=None, order=None,
                discrete=None, hover_cols=None, title="PCA 3D", opacity=0.7,
                marker_size=4, width=900, height=750, continuous_scale="Viridis",
                detailed_features=False, images=None):
    """Wykres PCA 3D z wyników run_pca. Parametry jak w plot_pca_2d."""
    return prepare_for_pca_plots(res, dims, color, colors, order, discrete, hover_cols, title,
                                 opacity, marker_size, width, height, continuous_scale,
                                 detailed_features, images)


# ---------------------------------------------------------------------------
# UMAP / t-SNE
# ---------------------------------------------------------------------------

EMBEDDING_NAMES = {"umap": "UMAP", "tsne": "tSNE"}


def run_embedding(data, cols, method="umap", meta_cols=None, n_components=2,
                  random_state=42, **params):
    """
    Nieliniowe rzutowanie kolumn `cols` do 2 lub 3 wymiarów: UMAP albo t-SNE.

    Dane nie są skalowane - jeśli kolumny mają różne skale, najpierw normalize_data.

    method: "umap" albo "tsne".
    meta_cols: kolumny z `data` dołączane do wyników (do kolorowania / hovera).
    random_state: ziarno losowania; obie metody są losowe, więc bez stałego ziarna
                  każde uruchomienie daje inny układ punktów.
    **params: przekazywane do UMAP / TSNE, najważniejsze:
        UMAP:  n_neighbors (domyślnie 15) - ilu sąsiadów brać pod uwagę: mało = struktura
               lokalna (drobne skupiska), dużo = struktura globalna;
               min_dist (0.1) - jak ciasno mogą leżeć punkty: mało = zwarte skupiska;
               metric ("euclidean").
        t-SNE: perplexity (30) - ok. "efektywna liczba sąsiadów", musi być < liczby wierszy;
               max_iter (1000), metric ("euclidean").

    Zwraca obiekt z polami: scores, model, X, features, method.

    Interpretacja: obie metody zachowują głównie SĄSIEDZTWO punktów. Odległości między
    skupiskami i wielkości skupisk (szczególnie w t-SNE) nie mają ilościowego znaczenia,
    a osie nie mają interpretacji (w przeciwieństwie do PC w PCA).
    """
    X = _prepare_X(data, cols)
    X_in = X.to_numpy()

    if method == "umap":
        # import wewnątrz funkcji: umap-learn ładuje się kilka sekund (numba),
        # a reszta modułu działa też bez niego
        import umap
        params = {"n_neighbors": 15, "min_dist": 0.1, **params}
        # stałe ziarno wymusza w UMAP 1 wątek; podanie n_jobs=1 wprost usuwa ostrzeżenie
        if random_state is not None:
            params.setdefault("n_jobs", 1)
        model = umap.UMAP(n_components=n_components, random_state=random_state, **params)
    elif method == "tsne":
        # init="pca" -> start z układu PCA: stabilniejszy i lepiej zachowuje strukturę globalną
        params = {"perplexity": 30, "init": "pca", **params}
        model = TSNE(n_components=n_components, random_state=random_state, **params)
    else:
        raise ValueError(f"Nieznana metoda: {method} (dostępne: 'umap', 'tsne')")

    Z = model.fit_transform(X_in)
    names = [f"{EMBEDDING_NAMES[method]}{i + 1}" for i in range(Z.shape[1])]
    scores = _attach_meta(pd.DataFrame(Z, columns=names, index=X.index), data, meta_cols)

    return SimpleNamespace(scores=scores, model=model, X=X_in, features=X, method=method)


def plot_embedding(res, dims=None, color=None, colors=None, order=None, discrete=None,
                   hover_cols=None, title=None, opacity=0.7, marker_size=None, width=900,
                   height=None, continuous_scale="Viridis", detailed_features=False,
                   images=None):
    """
    Wykres 2D / 3D z wyników run_embedding (UMAP / t-SNE).

    dims: nazwy osi, np. ("UMAP1", "UMAP2"); None = wszystkie składowe z run_embedding
          (2 -> wykres 2D, 3 -> wykres 3D).
    Pozostałe parametry jak w plot_pca_2d (color, colors, order, discrete, hover_cols,
    detailed_features, images).
    """
    # nazwy składowych = kolumny scores z prefiksem metody (UMAP1, UMAP2, ... / tSNE1, ...)
    prefix = EMBEDDING_NAMES[res.method]
    dims = list(dims or [c for c in res.scores.columns if c.startswith(prefix)])
    is_3d = len(dims) == 3

    # domyślne rozmiary jak w plot_pca_2d / plot_pca_3d
    marker_size = marker_size or (4 if is_3d else 7)
    height = height or (750 if is_3d else 650)
    title = title or f"{prefix} {'3D' if is_3d else '2D'}"

    return prepare_for_pca_plots(res, dims, color, colors, order, discrete, hover_cols, title,
                                 opacity, marker_size, width, height, continuous_scale,
                                 detailed_features, images)


# ---------------------------------------------------------------------------
# Tendencja do skupień: VAT, iVAT i porównanie K-Means z modelem zerowym
#
# Pytanie: czy zdjęcia tworzą wyraźne grupy, czy raczej ciągłe kontinuum?
# VAT / iVAT pokazują to obrazkiem, null_comparison - liczbowo, względem danych
# "bez skupień" (model zerowy). Dane nie są skalowane - w razie potrzeby normalize_data.
# ---------------------------------------------------------------------------

def vat(D):
    """
    VAT - Visual Assessment of cluster Tendency (Bezdek & Hathaway, 2002).

    Zmienia kolejność wierszy / kolumn macierzy odległości D tak, żeby podobne punkty
    leżały obok siebie. Skupiska widać wtedy jako ciemne kwadraty na przekątnej.

    Zwraca: D_vat (macierz po zmianie kolejności), order (zastosowana permutacja).
    """
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    # start od jednego z dwóch najbardziej odległych punktów (skraj chmury)
    start = np.unravel_index(np.argmax(D), D.shape)[0]

    order = np.empty(n, dtype=int)
    order[0] = start
    visited = np.zeros(n, dtype=bool)
    visited[start] = True
    # min_dist[i] = odległość punktu i od najbliższego punktu już dodanego do kolejności
    min_dist = D[start].copy()

    # algorytm Prima (minimalne drzewo rozpinające): w każdym kroku dokładamy
    # nieodwiedzony punkt najbliższy zbiorowi odwiedzonych
    for t in range(1, n):
        candidate = np.where(visited, np.inf, min_dist)
        j = int(np.argmin(candidate))
        order[t] = j
        visited[j] = True
        min_dist = np.minimum(min_dist, D[j])

    # np.ix_ -> ta sama permutacja dla wierszy i kolumn
    return D[np.ix_(order, order)], order


def ivat(D_vat):
    """
    iVAT - improved VAT (Havens & Bezdek, 2012), wersja rekurencyjna O(n²).

    Wejście: macierz po vat(). Każdą odległość zastępuje odległość "minimax": najmniejszy
    możliwy NAJDŁUŻSZY pojedynczy skok na ścieżce między dwoma punktami. Punkty połączone
    łańcuchem bliskich sąsiadów są wtedy "blisko", nawet jeśli leżą daleko w linii prostej,
    więc kwadraty na przekątnej są wyraźniejsze (także dla wydłużonych skupisk).
    """
    D_vat = np.asarray(D_vat, dtype=float)
    n = D_vat.shape[0]
    D_star = np.zeros_like(D_vat)

    for r in range(1, n):
        # najbliższy wcześniejszy punkt w kolejności VAT = jego rodzic w drzewie rozpinającym
        j = int(np.argmin(D_vat[r, :r]))
        hop = D_vat[r, j]
        # ścieżka z r do każdego wcześniejszego c prowadzi przez j:
        # najdłuższy skok = max(skok r -> j, najdłuższy skok na ścieżce j -> c)
        D_star[r, :r] = np.maximum(hop, D_star[j, :r])
        D_star[r, j] = hop
        D_star[:r, r] = D_star[r, :r]  # symetria

    return D_star


def run_vat(data, cols=None, metric="euclidean", max_points=3000, random_state=0):
    """
    Macierz odległości + VAT + iVAT dla kolumn `cols` (domyślnie wszystkich liczbowych).

    metric: miara odległości dla scipy pdist ("euclidean", "cityblock", "cosine", ...).
    max_points: przy większej liczbie wierszy losowana jest podpróbka (macierz n × n
                zajmuje pamięć rosnącą z n²; 3000 punktów ≈ 70 MB).

    Zwraca obiekt z polami: D_vat, D_ivat, order, index (nazwy wierszy w kolejności VAT).
    """
    X = _prepare_X(data, cols if cols is not None else _resolve_cols(data, None))
    if len(X) > max_points:
        rng = np.random.default_rng(random_state)
        X = X.iloc[np.sort(rng.choice(len(X), size=max_points, replace=False))]
        print(f"Podpróbka: {max_points} z {len(data)} wierszy.")

    # pdist liczy odległości każdej pary raz, squareform rozkłada je do pełnej macierzy n × n
    D = squareform(pdist(X.to_numpy(), metric=metric))
    D_vat, order = vat(D)
    # index w kolejności VAT -> wiadomo, które zdjęcie jest w którym wierszu obrazka
    return SimpleNamespace(D_vat=D_vat, D_ivat=ivat(D_vat), order=order, index=X.index[order])


def plot_vat_ivat(res, labels=None, colors=None, order=None, title="", cmap="gray",
                  figsize=(13, 6.5)):
    """
    Obrazy VAT i iVAT obok siebie (ciemne = podobne). Skupisko = ciemny kwadrat na przekątnej.

    labels: Series z etykietą każdego wiersza (np. df["target_emotion"]) -> nad obrazami
            pasek kolorów w tej samej kolejności co wiersze VAT. Pozwala sprawdzić, czy
            ciemne kwadraty pokrywają się z kategoriami.
    colors: {etykieta: kolor}, order: kolejność etykiet w legendzie.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    strip = None
    if labels is not None:
        # etykiety w kolejności VAT (wyrównanie po indeksie, nie po pozycji)
        lab = labels.reindex(res.index)
        levels = list(order or (colors.keys() if colors else lab.dropna().unique()))
        if colors is None:
            palette = sns.color_palette("tab20", len(levels))
            colors = dict(zip(levels, palette))
        # jeden wiersz pikseli RGB; etykiety bez koloru (i braki) na szaro
        strip = np.array([[to_rgb(colors.get(v, "#cccccc")) for v in lab]])

    for ax, M, name in zip(axes, [res.D_vat, res.D_ivat], ["VAT", "iVAT"]):
        ax.imshow(M, cmap=cmap, interpolation="nearest")
        ax.set_title(f"{name} {title}".strip(), pad=30 if strip is not None else 6)
        ax.set_xticks([])
        ax.set_yticks([])
        if strip is not None:
            # wąska oś doklejona nad obrazem, ta sama szerokość -> pasek dokładnie nad kolumnami
            top = make_axes_locatable(ax).append_axes("top", size="4%", pad=0.05)
            top.imshow(strip, aspect="auto", interpolation="nearest")
            top.set_axis_off()

    if strip is not None:
        present = set(lab.dropna())
        handles = [Patch(color=colors[v], label=v) for v in levels if v in present and v in colors]
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.tight_layout()
    plt.show()


# --- modele zerowe: dane "bez skupień" o tych samych podstawowych własnościach co X ---

def null_gaussian(X, rng):
    """Rozkład normalny z tą samą średnią i kowariancją (jedna skorelowana "chmura")."""
    return rng.multivariate_normal(X.mean(axis=0), np.cov(X, rowvar=False), size=len(X))


def null_pca_permute(X, rng):
    """Permutacja współrzędnych w przestrzeni PCA: zachowuje rozkład każdej składowej
    i korelacje liniowe, niszczy resztę struktury (w tym skupienia)."""
    mu = X.mean(axis=0)
    Xc = X - mu
    # SVD: wiersze Vt = kierunki składowych; Z = współrzędne punktów na tych kierunkach
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt.T
    return null_permute(Z, rng) @ Vt + mu


def null_pca_uniform(X, rng):
    """Rozkład jednostajny w prostopadłościanie wyznaczonym przez osie PCA
    (referencja ze statystyki gap, Tibshirani i in., 2001). Konserwatywny."""
    mu = X.mean(axis=0)
    Xc = X - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    Z = Xc @ Vt.T
    Zn = rng.uniform(Z.min(axis=0), Z.max(axis=0), size=Z.shape)
    return Zn @ Vt + mu


def null_uniform_box(X, rng):
    """Rozkład jednostajny w zakresie min-max każdej cechy. Niszczy korelacje ->
    przy skorelowanych cechach fałszywie wykrywa skupienia."""
    return rng.uniform(X.min(axis=0), X.max(axis=0), size=X.shape)


def null_permute(X, rng):
    """Niezależne przetasowanie każdej kolumny: zachowuje rozkłady cech, niszczy
    korelacje -> przy skorelowanych cechach fałszywie wykrywa skupienia."""
    Xn = X.copy()
    for c in range(X.shape[1]):
        Xn[:, c] = rng.permutation(Xn[:, c])
    return Xn


NULLS = {
    "gaussian": null_gaussian,
    "pca_permute": null_pca_permute,
    "pca_uniform": null_pca_uniform,
    "uniform_box": null_uniform_box,
    "permute": null_permute,
}


def _kmeans_scores(X, k, random_state, sil_sample):
    # silhouette: jak dobrze punkty pasują do swojego skupiska vs najbliższego innego (−1..1);
    # inertia: suma kwadratów odległości od środków skupisk (do statystyki gap)
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit(X)
    sil = silhouette_score(X, km.labels_, sample_size=min(sil_sample, len(X)),
                           random_state=random_state)
    return sil, km.inertia_


def null_comparison(data, cols=None, k_range=range(2, 11), null="gaussian", n_null=20,
                    sil_sample=3000, random_state=0):
    """
    K-Means na prawdziwych danych vs na n_null zbiorach z modelu zerowego (bez skupień).

    Sam silhouette nie wystarczy: K-Means zawsze coś podzieli, a wydłużona chmura bez
    skupień też daje sensowny silhouette. Liczy się, o ile prawdziwe dane wypadają lepiej
    niż dane bez skupień o tych samych podstawowych własnościach.

    null: "gaussian" (domyślnie) i "pca_permute" - zachowują korelacje cech, właściwe przy
          skorelowanych skalach; "pca_uniform" - konserwatywny; "uniform_box" i "permute"
          niszczą korelacje, więc przy skorelowanych cechach dają fałszywe "skupienia".
    k_range: musi zaczynać się od 2 (k = 1 jest dodawane automatycznie do statystyki gap).
    n_null: liczba zbiorów zerowych; najmniejsze możliwe p = 1 / (n_null + 1).

    Zwraca obiekt z polami:
        table: per k - sil_real, sil_null_mean, sil_null_std, sil_z, sil_p, gap, gap_se
        gap_best_k: k wskazane regułą Tibshiraniego (1 = brak struktury skupień), null.
    """
    if list(k_range)[0] != 2:
        raise ValueError("k_range musi zaczynać się od 2 (np. range(2, 11)).")
    X = _prepare_X(data, cols if cols is not None else _resolve_cols(data, None)).to_numpy()
    rng = np.random.default_rng(random_state)
    make_null = NULLS[null]
    ks = list(k_range)

    # zbiory zerowe losowane raz i używane dla każdego k (porównanie przy tych samych danych)
    null_sets = [make_null(X, rng) for _ in range(n_null)]

    # statystyka gap: Gap(k) = średnia log(W) na danych zerowych − log(W) na prawdziwych,
    # W = suma kwadratów wewnątrz skupisk. k = 1 ("brak skupień"): W = suma kwadratów od średniej
    log_w1 = lambda A: np.log(((A - A.mean(axis=0)) ** 2).sum())
    log_w1_null = np.array([log_w1(Xn) for Xn in null_sets])
    # błąd standardowy jak u Tibshiraniego: sd · √(1 + 1/B)
    gaps = [log_w1_null.mean() - log_w1(X)]
    gap_ses = [log_w1_null.std() * np.sqrt(1 + 1 / n_null)]

    rows = []
    for k in ks:
        sil_r, inert_r = _kmeans_scores(X, k, random_state, sil_sample)
        scores = [_kmeans_scores(Xn, k, random_state + b + 1, sil_sample)
                  for b, Xn in enumerate(null_sets)]
        sils = np.array([s for s, _ in scores])
        log_w = np.log([w for _, w in scores])

        gaps.append(log_w.mean() - np.log(inert_r))
        gap_ses.append(log_w.std() * np.sqrt(1 + 1 / n_null))
        rows.append({
            "k": k,
            "sil_real": sil_r,
            "sil_null_mean": sils.mean(),
            "sil_null_std": sils.std(ddof=1),
            # o ile SD zbiorów zerowych prawdziwy silhouette przewyższa średnią zerową
            "sil_z": (sil_r - sils.mean()) / (sils.std(ddof=1) + 1e-12),
            # empiryczne p: odsetek zbiorów zerowych co najmniej tak dobrych jak dane
            # (+1 w liczniku i mianowniku -> p nigdy nie wynosi 0)
            "sil_p": (1 + (sils >= sil_r).sum()) / (n_null + 1),
            "gap": gaps[-1],
            "gap_se": gap_ses[-1],
        })

    # reguła Tibshiraniego: najmniejsze k, dla którego Gap(k) >= Gap(k+1) − se(k+1);
    # k = 1 na początku listy, więc reguła może wskazać "brak skupień"
    gk = [1] + ks
    best = next((gk[i] for i in range(len(gk) - 1) if gaps[i] >= gaps[i + 1] - gap_ses[i + 1]),
                None)
    # brak k spełniającego regułę = gap rośnie do końca zakresu; wtedy zwracamy ostatnie k,
    # ale to NIE jest wskazanie optimum (flaga gap_no_stop)
    gap_no_stop = best is None

    return SimpleNamespace(table=pd.DataFrame(rows).set_index("k"), null=null, n_null=n_null,
                           gap_best_k=int(gk[-1] if gap_no_stop else best),
                           gap_no_stop=gap_no_stop, gap_k1=float(gaps[0]))


def plot_null_comparison(res, title=""):
    """Silhouette: dane vs pasmo modelu zerowego, z-score i statystyka gap."""
    t = res.table
    k = t.index
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    ax = axes[0]
    m, s = t["sil_null_mean"], t["sil_null_std"]
    # pasmo ±2 SD: zakres, w którym mieszczą się typowe wyniki danych bez skupień
    ax.fill_between(k, m - 2 * s, m + 2 * s, alpha=0.3, label="null ±2 SD")
    ax.plot(k, m, "--", label=f"null: średnia ({res.null})")
    ax.plot(k, t["sil_real"], "o-", label="dane")
    ax.set_xlabel("k")
    ax.set_ylabel("silhouette")
    ax.legend()
    ax.set_title("Silhouette: dane vs null")

    ax = axes[1]
    ax.bar(k, t["sil_z"])
    ax.axhline(2, color="red", ls="--", lw=1, label="z = 2")
    ax.set_xlabel("k")
    ax.set_ylabel("z")
    ax.legend()
    ax.set_title("O ile dane przewyższają null")

    ax = axes[2]
    ax.errorbar(k, t["gap"], yerr=t["gap_se"], fmt="o-", capsize=3)
    gap_label = ("reguła gap: brak zatrzymania" if res.gap_no_stop
                 else f"reguła gap: k = {res.gap_best_k}")
    ax.axvline(res.gap_best_k, color="green", ls=":", label=gap_label)
    ax.set_xlabel("k")
    ax.set_ylabel("gap")
    ax.legend()
    ax.set_title("Statystyka gap")

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def summarize_null_comparison(res, z_threshold=2.0):
    """Krótki werdykt tekstowy + tabela wyników."""
    t = res.table
    print(f"Null: {res.null} ({res.n_null} zbiorów; najmniejsze możliwe p = "
          f"{1 / (res.n_null + 1):.3f})")
    if res.gap_no_stop:
        print(f"Reguła gap: brak zatrzymania - gap rośnie do końca zakresu (k = {t.index[-1]}), "
              f"więc nie wskazuje liczby skupień.")
    else:
        print(f"Reguła gap (z k = 1): k = {res.gap_best_k}")
    # przewaga silhouette nad średnią zerową
    diff = t["sil_real"] - t["sil_null_mean"]
    if t["sil_z"].max() < z_threshold or res.gap_best_k == 1:
        print("-> Dane NIE są wyraźnie lepsze od modelu zerowego: podział na skupienia "
              "jest prawdopodobnie arbitralny.")
    else:
        # k wybierane po wielkości przewagi, nie po z: z rośnie sztucznie, gdy
        # rozrzut wyników zerowych przypadkiem jest mały
        print(f"-> Dane są lepsze od modelu zerowego; największa przewaga silhouette "
              f"przy k = {diff.idxmax()} (+{diff.max():.3f}).")
    return t


# ---------------------------------------------------------------------------
# Klasteryzacja
#
# Wszystkie funkcje przyjmują DataFrame + listę kolumn (dane NIE są skalowane -
# w razie potrzeby najpierw normalize_data). Etykiety skupień to Series z indeksem
# danych (nazwy zdjęć); -1 = szum (tylko metody gęstościowe).
# ---------------------------------------------------------------------------

def _relabel_by_size(labels):
    # numeracja skupień od największego (0) do najmniejszego; szum (-1) bez zmian.
    # Metody numerują skupienia dowolnie, a tak tabele i wykresy łatwiej porównywać
    sizes = labels[labels != -1].value_counts()
    mapping = {old: new for new, old in enumerate(sizes.index)}
    mapping[-1] = -1
    return labels.map(mapping)


# --- spójne kolory skupisk ---
# Numer skupiska -> zawsze ten sam kolor, we wszystkich wykresach i algorytmach. Żeby ten sam
# numer oznaczał tę samą grupę zdjęć, podziały dopasowujemy do wspólnego podziału
# odniesienia (align_labels / parametr align_to). Paleta: 8 barw sprawdzonych pod kątem
# daltonizmu; szum (-1) na szaro.
CLUSTER_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                  "#e87ba4", "#008300", "#6250d6", "#e34948"]
# skupiska 8+ (rzadkie) - jaśniejsze barwy, żeby odróżniały się od 8 głównych
CLUSTER_COLORS_EXTRA = ["#9edae5", "#c5b0d5", "#c49c94", "#dbdb8d", "#aec7e8", "#ffbb78"]
NOISE_COLOR = "#c8c8c8"


def cluster_color(c):
    """Kolor skupiska o numerze c (-1 = szum)."""
    c = int(c)
    if c < 0:
        return NOISE_COLOR
    if c < len(CLUSTER_COLORS):
        return CLUSTER_COLORS[c]
    return CLUSTER_COLORS_EXTRA[(c - len(CLUSTER_COLORS)) % len(CLUSTER_COLORS_EXTRA)]


def cluster_colors(labels):
    """{numer skupiska: kolor} dla wszystkich skupisk w `labels` (do legend)."""
    return {c: cluster_color(c) for c in sorted(pd.unique(labels))}


def _cluster_name(c, n=None):
    # podpis skupiska w legendach / osiach
    name = "szum" if c == -1 else f"skupisko {c}"
    return f"{name} (n={n})" if n is not None else name


def align_labels(labels, anchor):
    """
    Zmienia numery skupisk `labels` tak, żeby pasowały do podziału odniesienia `anchor`.

    Algorytm węgierski: dopasowanie skupisk 1:1, które maksymalizuje liczbę wspólnych
    zdjęć. Skupisko dopasowane do skupiska c z `anchor` dostaje numer c (a więc i jego
    kolor). Skupiska bez pary (gdy `labels` ma więcej skupisk) dostają kolejne wolne numery,
    od największego. Szum (-1) bez zmian. Sam podział się nie zmienia - tylko numery.
    """
    common = labels.index.intersection(anchor.index)
    own = labels[labels != -1].value_counts().index.tolist()  # od największego
    ref = sorted(set(anchor[common]) - {-1})
    # tabela: wiersze = skupiska labels, kolumny = skupiska anchor, liczba wspólnych zdjęć
    C = pd.crosstab(labels[common], anchor[common]).reindex(index=own, columns=ref, fill_value=0)
    rows, cols = linear_sum_assignment(-C.to_numpy())
    mapping = {own[r]: ref[c] for r, c in zip(rows, cols) if C.iat[r, c] > 0}
    next_id = max(set(anchor) | {-1}) + 1
    for c in own:
        if c not in mapping:
            mapping[c] = next_id
            next_id += 1
    mapping[-1] = -1
    return labels.map(mapping)


def run_clustering(data, cols, method="kmeans", n_clusters=None, random_state=0, align_to=None,
                   **params):
    """
    Jedna klasteryzacja kolumn `cols`.

    method:
      "kmeans"        K-Means - punkt odniesienia; skupienia kuliste, podobnej wielkości.
      "kmedoids"      K-Medoids (FasterPAM) - środkiem skupiska jest prawdziwe zdjęcie
                      (medoid), mniej wrażliwy na wartości odstające niż K-Means.
      "gmm"           mieszanina rozkładów normalnych; covariance_type: "full" (dowolne
                      elipsy), "diag" (elipsy wzdłuż osi), "tied" (ten sam kształt dla
                      wszystkich), "spherical" (kule o różnej wielkości).
      "agglomerative" hierarchiczna; linkage: "ward" (minimalny wzrost wariancji, zwarte
                      skupiska), "average" (średnia odległość), "complete" (maksymalna odległość).
      "hdbscan"       gęstościowa, sama dobiera liczbę skupień i oznacza szum;
                      min_cluster_size (domyślnie 15), min_samples.
      "dbscan"        gęstościowa ze stałym promieniem eps (dobór: plot_k_distance); min_samples.
      "optics"        jak DBSCAN, ale bez jednego eps (różne gęstości); min_samples, xi.
    n_clusters: liczba skupień (kmeans, kmedoids, gmm, agglomerative).
    align_to: podział odniesienia (Series etykiet) -> numery skupisk dopasowane do niego
              (align_labels), więc ta sama grupa ma ten sam numer i kolor we wszystkich
              metodach. None = numeracja od największego skupiska.
    **params: dodatkowe parametry modelu (np. linkage="average", covariance_type="diag").

    Zwraca obiekt z polami: labels (Series; -1 = szum), model, method, name (krótki opis do
    tabel i legend), label_map ({numer skupiska w modelu: numer w labels}, np. dla kolumn
    predict_proba GMM).
    """
    X = _prepare_X(data, cols).to_numpy()
    index = data[cols].dropna().index

    if method == "kmeans":
        model = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state, **params)
    elif method == "kmedoids":
        # import wewnątrz: biblioteka potrzebna tylko tutaj; metric="euclidean", bo domyślnie
        # kmedoids oczekuje gotowej macierzy odległości ("precomputed")
        import kmedoids
        params = {"metric": "euclidean", "method": "fasterpam", **params}
        model = kmedoids.KMedoids(n_clusters, random_state=random_state, **params)
    elif method == "gmm":
        # n_init=5 -> 5 startów, wybierany najlepszy (EM łatwo utyka w lokalnym optimum)
        params = {"covariance_type": "full", "n_init": 5, **params}
        model = GaussianMixture(n_components=n_clusters, random_state=random_state, **params)
    elif method == "agglomerative":
        params = {"linkage": "ward", **params}
        model = AgglomerativeClustering(n_clusters=n_clusters, **params)
    elif method == "hdbscan":
        # copy=True: HDBSCAN nie nadpisuje danych wejściowych (i bez ostrzeżenia sklearn 1.9)
        params = {"min_cluster_size": 15, "copy": True, **params}
        model = HDBSCAN(**params)
    elif method == "dbscan":
        model = DBSCAN(**params)
    elif method == "optics":
        model = OPTICS(**params)
    else:
        raise ValueError(f"Nieznana metoda: {method}")

    # GMM i sklearnowe modele mają fit_predict; kmedoids zwraca etykiety w labels_
    raw = model.fit_predict(X) if hasattr(model, "fit_predict") else model.fit(X).labels_
    labels = _relabel_by_size(pd.Series(raw, index=index, name="cluster"))
    if align_to is not None:
        labels = align_labels(labels, align_to)
    label_map = {int(r): int(l) for r, l in zip(raw, labels.to_numpy())}

    # opis: metoda + wariant + k albo najważniejszy parametr metod gęstościowych
    variant = params.get("linkage") or (params.get("covariance_type") if method == "gmm" else None)
    detail = (f"k={n_clusters}" if n_clusters is not None
              else ", ".join(f"{p}={params[p]}" for p in ("min_cluster_size", "eps", "min_samples", "xi")
                             if p in params))
    name = " ".join(filter(None, [method, variant])) + (f" ({detail})" if detail else "")
    return SimpleNamespace(labels=labels, model=model, method=method, name=name,
                           label_map=label_map)


def cluster_scores(data, cols, labels, reference=None):
    """
    Miary jakości jednego podziału.

    Wewnętrzne (bez wiedzy o prawdziwych etykietach), liczone BEZ punktów szumu:
      silhouette          −1..1, im wyżej tym lepiej (punkty bliżej swojego skupiska niż innych)
      davies_bouldin      ≥ 0, im NIŻEJ tym lepiej (skupiska zwarte i odległe od siebie)
      calinski_harabasz   ≥ 0, im wyżej tym lepiej (wariancja między / wewnątrz skupisk)
    Zewnętrzne (gdy podano `reference`, np. target_emotion), szum = osobna grupa:
      ARI                 zgodność par zdjęć z etykietami, 0 = jak losowo, 1 = identycznie
      AMI                 wspólna informacja skorygowana o przypadek, 0 = jak losowo, 1 = identycznie;
                          mniej wrażliwa na nierówne wielkości i różną liczbę skupisk
      NMI                 wspólna informacja, 0..1 (bez korekty: rośnie z liczbą skupisk)
    Uwaga: metody z szumem odrzucają trudne punkty, więc ich miary wewnętrzne są zawyżone -
    czytaj je razem z kolumną "szum %".
    """
    X = data.loc[labels.index, cols].to_numpy()
    mask = (labels != -1).to_numpy()
    lab = labels.to_numpy()
    n = len(np.unique(lab[mask]))

    row = {"n_clusters": n, "szum %": 100 * (~mask).mean(),
           "najmniejsze": int(labels[mask].value_counts().min()) if n else 0}
    # miary wewnętrzne wymagają co najmniej 2 skupisk
    if n >= 2:
        row["silhouette"] = silhouette_score(X[mask], lab[mask])
        row["davies_bouldin"] = davies_bouldin_score(X[mask], lab[mask])
        row["calinski_harabasz"] = calinski_harabasz_score(X[mask], lab[mask])
    else:
        row.update(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
    if reference is not None:
        ref = reference.reindex(labels.index)
        row["ARI"] = adjusted_rand_score(ref, lab)
        row["AMI"] = adjusted_mutual_info_score(ref, lab)
        row["NMI"] = normalized_mutual_info_score(ref, lab)
    return row


def _within_ss(X, labels):
    # suma kwadratów odległości od środka skupiska (= inercja K-Means), bez szumu
    X, lab = np.asarray(X), np.asarray(labels)
    return sum(((X[lab == c] - X[lab == c].mean(axis=0)) ** 2).sum()
               for c in np.unique(lab) if c != -1)


def compare_clusterings(data, cols, results, reference=None):
    """Tabela miar (cluster_scores) dla listy wyników run_clustering; wiersz = podział."""
    return pd.DataFrame({r.name: cluster_scores(data, cols, r.labels, reference)
                         for r in results}).T


def cluster_grid(data, cols, methods, k_range=range(2, 13), reference=None, random_state=0):
    """
    Te same miary dla wielu metod i wielu k (do wyboru liczby skupień).

    methods: {etykieta: parametry run_clustering}, np.
             {"K-Means": {"method": "kmeans"},
              "Ward": {"method": "agglomerative", "linkage": "ward"}}
    Zwraca DataFrame z indeksem (metoda, k); kolumna "inertia" = suma kwadratów odległości
    od środków skupisk (dla K-Means to jego inercja; dla innych metod ta sama miara).
    """
    rows = {}
    for label, spec in methods.items():
        for k in k_range:
            res = run_clustering(data, cols, n_clusters=k, random_state=random_state, **spec)
            rows[(label, k)] = cluster_scores(data, cols, res.labels, reference)
            rows[(label, k)]["inertia"] = _within_ss(data.loc[res.labels.index, cols], res.labels)
    return pd.DataFrame(rows).T.rename_axis(["metoda", "k"])


def plot_cluster_metrics(grid, metrics=("silhouette", "davies_bouldin", "ARI"), title=""):
    """Miary z cluster_grid w funkcji k, jedna linia na metodę."""
    metrics = [m for m in metrics if m in grid.columns]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False)
    better = {"davies_bouldin": "niżej = lepiej"}
    for ax, m in zip(axes[0], metrics):
        # unstack: wiersze = k, kolumny = metody -> jedna linia na metodę
        grid[m].astype(float).unstack(0).plot(ax=ax, marker="o")
        ax.set_title(f"{m} ({better.get(m, 'wyżej = lepiej')})")
        ax.set_xlabel("k")
        ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def gmm_bic(data, cols, k_range=range(1, 13), covariance_types=("full", "diag", "tied", "spherical"),
            random_state=0, n_init=5):
    """
    BIC mieszanin gaussowskich dla każdego k i typu kowariancji (+ wykres).

    BIC = dopasowanie modelu karane za liczbę parametrów; NIŻSZY = lepszy. Pozwala porównać
    także k = 1 (jedna chmura, brak skupień). "full" ma najwięcej parametrów (osobna
    macierz kowariancji 12 × 12 na skupisko), "spherical" najmniej.
    Zwraca DataFrame: wiersze = k, kolumny = typy kowariancji.
    """
    X = _prepare_X(data, cols).to_numpy()
    bic = pd.DataFrame(index=pd.Index(list(k_range), name="k"), columns=list(covariance_types),
                       dtype=float)
    for cov in covariance_types:
        for k in k_range:
            gm = GaussianMixture(n_components=k, covariance_type=cov, n_init=n_init,
                                 random_state=random_state).fit(X)
            bic.loc[k, cov] = gm.bic(X)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bic.plot(ax=ax, marker="o")
    # minimum każdego typu kowariancji oznaczone gwiazdką
    for cov in bic.columns:
        k_best = bic[cov].idxmin()
        ax.plot(k_best, bic.loc[k_best, cov], "*", color="black", ms=12)
    ax.set_xlabel("k")
    ax.set_ylabel("BIC (niżej = lepiej)")
    ax.set_title("GMM: BIC wg liczby skupień i typu kowariancji (★ = minimum)")
    plt.tight_layout()
    plt.show()
    return bic


def _elbow(x, y, increasing=False):
    """
    Łokieć / kolano krzywej: punkt najdalej od prostej łączącej jej końce (uproszczony
    "kneedle", Satopää i in., 2011). increasing=False: krzywa malejąca i wypukła (inercja),
    True: rosnąca i wypukła (k-odległość). Zwraca pozycję punktu.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    xn = (x - x[0]) / (x[-1] - x[0])
    yn = (y - y.min()) / (y.max() - y.min())
    # po normalizacji do 0..1 prosta między końcami to y = x (rosnąca) albo y = 1 − x (malejąca);
    # łokieć = największa odległość krzywej pod tą prostą
    gap = xn - yn if increasing else (1 - xn) - yn
    return int(np.argmax(gap))


def plot_k_diagnostics(grid, bic=None, null_res=None, elbow_method="K-Means", title=""):
    """
    Miary w funkcji k na jednym rysunku (każda miara na osobnym wykresie):

    - silhouette (cluster_grid): wyżej = lepiej, szukamy maksimum,
    - inercja = suma kwadratów wewnątrz skupisk (cluster_grid): zawsze maleje z k, szukamy
      "łokcia" (zaznaczony dla `elbow_method`),
    - BIC mieszanin gaussowskich (gmm_bic): niżej = lepiej, ★ = minimum,
    - statystyka gap (null_comparison): reguła Tibshiraniego.

    Zwraca Series z k wskazanym przez każde kryterium.
    """
    sil = grid["silhouette"].astype(float).unstack(0)
    wss = grid["inertia"].astype(float).unstack(0)
    n_panels = 2 + (bic is not None) + (null_res is not None)
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4.2))
    best = {}

    ax = axes[0]
    sil.plot(ax=ax, marker="o", ms=4, lw=1.5)
    for m in sil.columns:
        best[f"silhouette: maksimum ({m})"] = int(sil[m].idxmax())
    ax.set_title("Silhouette (wyżej = lepiej)")

    ax = axes[1]
    wss.plot(ax=ax, marker="o", ms=4, lw=1.5)
    if elbow_method in wss.columns:
        k_el = int(wss.index[_elbow(wss.index, wss[elbow_method])])
        ax.axvline(k_el, ls=":", color="#444444", label=f"łokieć {elbow_method}: k = {k_el}")
        best[f"inercja: łokieć ({elbow_method})"] = k_el
    ax.set_title("Inercja (szukamy łokcia)")
    ax.set_ylabel("suma kwadratów wewnątrz skupisk")

    i = 2
    if bic is not None:
        ax = axes[i]
        i += 1
        bic.plot(ax=ax, marker="o", ms=4, lw=1.5)
        for cov in bic.columns:
            k_best = int(bic[cov].idxmin())
            ax.plot(k_best, bic.loc[k_best, cov], "*", color="black", ms=11)
            best[f"BIC: minimum (GMM {cov})"] = k_best
        ax.set_title("GMM: BIC (niżej = lepiej, ★ = minimum)")

    if null_res is not None:
        ax = axes[i]
        t = null_res.table
        ax.errorbar(t.index, t["gap"], yerr=t["gap_se"], fmt="o-", ms=4, capsize=3,
                    label=f"gap (null: {null_res.null})")
        rule = ("reguła gap: brak zatrzymania" if null_res.gap_no_stop
                else f"reguła gap: k = {null_res.gap_best_k}")
        ax.axvline(null_res.gap_best_k, color="#444444", ls=":", label=rule)
        best["gap: reguła Tibshiraniego"] = ("brak zatrzymania" if null_res.gap_no_stop
                                             else null_res.gap_best_k)
        ax.set_title("Statystyka gap (wyżej = bardziej zwarte niż null)")

    for ax in axes:
        ax.set_xlabel("k")
        ax.legend(fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()
    return pd.Series(best, name="sugerowane k")


def plot_clustree(data, cols, spec, k_range=range(1, 9), reference=None, random_state=0,
                  min_prop=0.1, title=None):
    """
    Diagram typu clustree (Zappia i Oshlack, 2018): jak skupiska dzielą się, gdy k rośnie.

    Wiersz = jedno k, węzeł = skupisko (pole ∝ liczba zdjęć). Krawędź łączy skupisko przy k−1
    ze skupiskiem przy k, jeśli mają wspólne zdjęcia: grubość ∝ liczba wspólnych zdjęć,
    nieprzezroczystość ∝ jaki odsetek nowego skupiska pochodzi z tego "rodzica"
    (pomijane krawędzie < min_prop). Numery (i kolory) dopasowane do poprzedniego k, więc
    skupisko, które przetrwało, zachowuje kolor.

    Czytanie: czyste drzewo (każde skupisko ma jednego rodzica) = stabilna, hierarchiczna
    struktura. Wiele półprzezroczystych krawędzi wchodzących do jednego węzła = przy tym k
    metoda przetasowuje zdjęcia między skupiskami, czyli podział jest arbitralny.

    spec: parametry run_clustering bez n_clusters, np. {"method": "kmeans"}.
    reference: np. target_emotion -> pod węzłem najczęstsza kategoria i jej udział.
    Zwraca {k: etykiety}.
    """
    ks = list(k_range)
    index = data[cols].dropna().index
    N = len(index)
    levels, prev = {}, None
    for k in ks:
        lab = (pd.Series(0, index=index, name="cluster") if k == 1 else
               run_clustering(data, cols, n_clusters=k, random_state=random_state, **spec).labels)
        if prev is not None:
            lab = align_labels(lab, prev)
        levels[k] = lab
        prev = lab

    # położenie węzłów: w każdym wierszu kolejność wg średniego położenia rodziców
    # (heurystyka barycentrum - mniej przecinających się krawędzi), równe odstępy
    pos = {}
    for i, k in enumerate(ks):
        clusters = sorted(set(levels[k]) - {-1})
        if i == 0:
            bary = {c: j for j, c in enumerate(clusters)}
        else:
            ct = pd.crosstab(levels[ks[i - 1]], levels[k]).drop(index=-1, columns=-1,
                                                               errors="ignore")
            px = pd.Series({p: pos[(ks[i - 1], p)] for p in ct.index})
            bary = {c: (ct[c] * px).sum() / ct[c].sum() for c in clusters}
        for j, c in enumerate(sorted(clusters, key=bary.get)):
            pos[(k, c)] = (j + 1) / (len(clusters) + 1)

    fig, ax = plt.subplots(figsize=(13, 1.15 * len(ks) + 1))
    for i in range(1, len(ks)):
        kp, kc = ks[i - 1], ks[i]
        ct = pd.crosstab(levels[kp], levels[kc]).drop(index=-1, columns=-1, errors="ignore")
        child_n = ct.sum(axis=0)
        for p in ct.index:
            for c in ct.columns:
                cnt = ct.loc[p, c]
                prop = cnt / child_n[c]
                if cnt == 0 or prop < min_prop:
                    continue
                ax.plot([pos[(kp, p)], pos[(kc, c)]], [-kp, -kc], color="#444444",
                        lw=0.5 + 8 * cnt / N, alpha=0.15 + 0.85 * prop, zorder=1,
                        solid_capstyle="round")

    for k in ks:
        lab = levels[k]
        sizes = lab[lab != -1].value_counts()
        for c, n in sizes.items():
            x = pos[(k, c)]
            ax.scatter(x, -k, s=40 + 1600 * n / N, color=cluster_color(c), edgecolor="white",
                       linewidth=1.5, zorder=3)
            text = f"{c}: n={n}"
            if reference is not None:
                top = reference.reindex(lab.index[lab == c]).value_counts(normalize=True)
                text += f"\n{top.index[0]} {top.iloc[0]:.0%}"
            ax.text(x + 0.012 + 0.03 * np.sqrt(n / N), -k, text, va="center", fontsize=7,
                    color="#333333", zorder=4)

    ax.set_yticks([-k for k in ks], [f"k = {k}" for k in ks])
    ax.set_xticks([])
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-ks[-1] - 0.6, -ks[0] + 0.6)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title(title or f"Clustree: {spec.get('method')} "
                          f"(krawędzie: odsetek skupiska z rodzica ≥ {min_prop:.0%})")
    fig.tight_layout()
    plt.show()
    return levels


def _strip_rgb(values, color_of):
    # jeden wiersz pikseli RGB: kolor każdej wartości w podanej kolejności
    return np.array([[to_rgb(color_of(v)) for v in values]])


def _add_strip(divider, rgb, where="top", size="3%", pad=0.03, extent=None):
    # wąska oś doklejona do wykresu (pasek etykiet); "left"/"right" -> pasek pionowy
    cax = divider.append_axes(where, size=size, pad=pad)
    img = rgb if where in ("top", "bottom") else rgb.transpose(1, 0, 2)
    cax.imshow(img, aspect="auto", interpolation="nearest", extent=extent)
    cax.set_axis_off()
    return cax


def _cluster_handles(labels):
    # elementy legendy: kolor + numer + liczebność skupiska
    sizes = labels.value_counts()
    return [Patch(color=cluster_color(c), label=_cluster_name(c, sizes[c]))
            for c in sorted(sizes.index, key=lambda c: (c == -1, c))]


def plot_dendrograms(data, cols, methods=("ward", "average", "complete"), p=None,
                     cuts=range(2, 8), k=4, align_to=None, reference=None, colors=None,
                     order=None, leaf_labels=False, height=4.5):
    """
    Dendrogramy klasteryzacji hierarchicznej (scipy), jeden na metodę łączenia, z liniami
    kandydujących cięć.

    Wysokość połączenia = odległość, przy której dwie grupy się łączą. Długie pionowe
    odcinki u góry = wyraźne skupiska: cięcie w miejscu długiego odstępu między kolejnymi
    połączeniami daje stabilny podział (kolumna "odstęp" w zwracanej tabeli).

    p: None = pełne drzewo (wszystkie zdjęcia); liczba = tylko ostatnie p połączeń
       (liczby w nawiasach = wielkość grupy).
    cuts: k, dla których rysowana jest linia cięcia (wysokość dająca dokładnie k skupisk).
    k: gałęzie w kolorach skupisk przy cięciu na k (wybrane cięcie - linia wyróżniona).
    align_to: podział odniesienia -> te same numery / kolory skupisk co w innych metodach.
    reference, colors, order: pasek etykiet (np. target_emotion) pod liśćmi pełnego drzewa.
    leaf_labels: True = nazwy zdjęć pod liśćmi w kolorach skupisk (tylko pełne drzewo;
                 przy setkach zdjęć czytelne dopiero po powiększeniu).

    Zwraca tabelę cięć: metoda, k, wysokość, odstęp do następnego połączenia.
    """
    X = _prepare_X(data, cols)
    index, n = X.index, len(X)
    fig, axes = plt.subplots(len(methods), 1, figsize=(16, height * len(methods)), squeeze=False)
    cut_rows = []
    ref_handles = []
    for ax, m in zip(axes[:, 0], methods):
        # linkage zwraca historię łączeń: (grupa a, grupa b, odległość, wielkość nowej grupy)
        Z = linkage(X.to_numpy(), method=m)
        lab = None
        node_cl = [None] * (2 * n - 1)
        if k:
            lab = _relabel_by_size(pd.Series(fcluster(Z, k, criterion="maxclust"), index=index,
                                             name="cluster"))
            if align_to is not None:
                lab = align_labels(lab, align_to)
            # węzeł n + i powstaje w i-tym połączeniu; ma kolor skupiska, jeśli obie łączone
            # gałęzie leżą w tym samym skupisku (czyli poniżej cięcia), inaczej szary
            node_cl[:n] = lab.tolist()
            for i, (a, b) in enumerate(Z[:, :2].astype(int)):
                node_cl[n + i] = node_cl[a] if node_cl[a] == node_cl[b] else None

        show_names = leaf_labels and p is None
        truncate = {} if p is None else {"truncate_mode": "lastp", "p": p}
        dn = dendrogram(Z, ax=ax, labels=index.tolist() if show_names else None,
                        no_labels=p is None and not show_names,
                        leaf_font_size=3 if show_names else 7,
                        link_color_func=lambda i: (cluster_color(node_cl[i])
                                                   if node_cl[i] is not None else "#666666"),
                        **truncate)

        # linia cięcia dla k: w połowie między połączeniem, po którym zostaje k grup,
        # a następnym (Z[-k] i Z[-(k − 1)])
        for kk in cuts:
            if not 2 <= kk <= n:
                continue
            low, high = Z[-kk, 2], Z[-kk + 1, 2]
            chosen = kk == k
            ax.axhline((low + high) / 2, ls="--", lw=1.2 if chosen else 0.7,
                       color="#222222" if chosen else "#999999")
            ax.text(1.005, (low + high) / 2, f"k = {kk}", transform=ax.get_yaxis_transform(),
                    va="center", fontsize=8, color="#222222",
                    fontweight="bold" if chosen else "normal")
            cut_rows.append({"metoda": m, "k": kk, "wysokość": (low + high) / 2,
                             "odstęp": high - low})

        if show_names:
            for t in ax.get_xticklabels():
                t.set_color(cluster_color(lab[t.get_text()]))
        elif p is None:
            div = make_axes_locatable(ax)
            leaves = dn["leaves"]
            extent = (0, 10 * n, 0, 1)  # scipy rysuje liście w x = 5, 15, 25, ...
            if lab is not None:
                _add_strip(div, _strip_rgb(lab.iloc[leaves], cluster_color), "bottom",
                           extent=extent)
            if reference is not None:
                rgb, ref_colors, levels = _label_strip(reference.reindex(index[leaves]),
                                                       colors, order)
                _add_strip(div, rgb, "bottom", extent=extent)
                present = set(reference.dropna())
                ref_handles = [Patch(color=ref_colors[v], label=v) for v in levels
                               if v in present and v in ref_colors]

        if lab is not None:
            ax.legend(handles=_cluster_handles(lab), loc="upper right", fontsize=7,
                      title=f"cięcie k = {k}", title_fontsize=7)
        ax.set_title(f"linkage = {m}" + (" (pasek pod drzewem: skupisko, emocja docelowa)"
                                         if reference is not None and p is None and not show_names
                                         else ""))
        ax.set_ylabel("odległość połączenia")
    if ref_handles:
        fig.legend(handles=ref_handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.tight_layout()
    plt.show()
    return pd.DataFrame(cut_rows).set_index(["metoda", "k"])


def plot_k_distance(data, cols, k=None, eps=None):
    """
    Wykres k-odległości do doboru eps w DBSCAN.

    Dla każdego punktu: odległość do k-tego najbliższego sąsiada, posortowana rosnąco.
    eps wybiera się w "kolanie" krzywej (miejsce, gdzie odległości zaczynają szybko rosnąć):
    punkty powyżej to kandydaci na szum. k = min_samples; domyślnie 2 × liczba cech
    (reguła Sandera i in., 1998). Kolano jest zaznaczane automatycznie (_elbow).
    eps: liczba lub lista - wybrane wartości jako poziome linie (+ % punktów powyżej).
    Zwraca posortowane odległości.
    """
    X = _prepare_X(data, cols).to_numpy()
    k = k or 2 * X.shape[1]
    # k + 1, bo najbliższym sąsiadem każdego punktu jest on sam (odległość 0)
    dist, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    d = np.sort(dist[:, -1])

    plt.figure(figsize=(8, 4.5))
    plt.plot(d, color="#2a78d6", lw=2)
    # pomocnicze linie percentyli - typowe miejsca kolana
    for q in (90, 95):
        plt.axhline(np.percentile(d, q), ls=":", color="gray")
        plt.text(0, np.percentile(d, q), f" {q}. percentyl = {np.percentile(d, q):.2f}",
                 va="bottom", fontsize=8, color="gray")
    # kolano wyznaczone automatycznie (punkt najdalej pod prostą łączącą końce krzywej)
    i_knee = _elbow(np.arange(len(d)), d, increasing=True)
    plt.plot(i_knee, d[i_knee], "o", color="#222222", ms=8,
             label=f"kolano: eps ≈ {d[i_knee]:.2f} ({100 * (d > d[i_knee]).mean():.1f}% powyżej)")
    # wybrane eps: punkty powyżej linii nie są punktami rdzenia (kandydaci na szum)
    for e in np.atleast_1d(eps if eps is not None else []):
        plt.axhline(e, ls="--", color="#e34948", lw=1.2,
                    label=f"eps = {e} ({100 * (d > e).mean():.1f}% powyżej)")
    plt.xlabel("punkty (posortowane)")
    plt.ylabel(f"odległość do {k}. sąsiada")
    plt.title(f"k-odległość (k = min_samples = {k})")
    plt.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    plt.show()
    return d


def plot_optics_reachability(res, reference=None, colors=None, order=None, eps=None, title=None):
    """
    Wykres osiągalności OPTICS (reachability plot) dla wyniku run_clustering(method="optics").

    Zdjęcia w kolejności OPTICS (sąsiedzi obok siebie), wysokość słupka = odległość
    osiągalności. Skupisko = "dolina" (ciąg niskich słupków) ograniczona wysokimi słupkami.
    Głębokie, szerokie doliny = gęste, wyraźne skupiska; płaski profil = brak struktury
    gęstościowej. Kolor słupka = skupisko (szum szary).

    eps: liczba lub lista -> pozioma linia; cięcie wykresu na tej wysokości odpowiada
         DBSCAN(eps, min_samples tego OPTICS): doliny poniżej linii to skupiska DBSCAN.
    reference, colors, order: pasek etykiet (np. target_emotion) pod wykresem.
    """
    model = res.model
    o = model.ordering_
    reach = model.reachability_[o].copy()
    # pierwszy punkt (i początki rozłącznych części) ma osiągalność ∞ -> rysujemy na górze skali
    top = np.nanmax(reach[np.isfinite(reach)]) * 1.05
    reach[~np.isfinite(reach)] = top
    lab = res.labels.iloc[o]

    fig, ax = plt.subplots(figsize=(15, 4.5))
    ax.bar(np.arange(len(reach)), reach, width=1.0, linewidth=0,
           color=[cluster_color(c) for c in lab])
    for e in np.atleast_1d(eps if eps is not None else []):
        ax.axhline(e, ls="--", color="#222222", lw=1, label=f"eps = {e} (cięcie typu DBSCAN)")
    ax.set_xlim(-0.5, len(reach) - 0.5)
    ax.set_ylabel("odległość osiągalności")
    ax.set_xticks([])
    handles = _cluster_handles(res.labels)
    if eps is not None:
        handles += ax.get_legend_handles_labels()[0]
    ax.legend(handles=handles, fontsize=7, loc="upper right")

    if reference is not None:
        div = make_axes_locatable(ax)
        rgb, ref_colors, levels = _label_strip(reference.reindex(lab.index), colors, order)
        _add_strip(div, rgb, "bottom", size="6%", pad=0.05)
        present = set(reference.dropna())
        fig.legend(handles=[Patch(color=ref_colors[v], label=v) for v in levels
                            if v in present and v in ref_colors],
                   loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    ax.set_title(title or f"OPTICS: wykres osiągalności - {res.name}"
                 + (" (pasek: emocja docelowa)" if reference is not None else ""))
    fig.tight_layout()
    plt.show()


def hdbscan_condensed_tree(res):
    """
    Drzewo skondensowane HDBSCAN (jak `condensed_tree_` w pakiecie hdbscan) z wyniku
    run_clustering(method="hdbscan"). sklearn nie udostępnia go publicznie, więc liczymy je
    z zapisanego drzewa pojedynczego wiązania tą samą funkcją, której używa sklearn.

    Zwraca DataFrame: parent, child, lambda (= 1 / odległość), child_size. child < n to
    zdjęcie "wypadające" ze skupiska parent; child ≥ n to podskupisko.
    """
    from sklearn.cluster._hdbscan._tree import _condense_tree
    model = res.model
    tree = pd.DataFrame(_condense_tree(model._single_linkage_tree_, model.min_cluster_size))
    tree = tree.rename(columns={"value": "lambda", "cluster_size": "child_size"})
    # identyczne zdjęcia (odległość 0) mają λ = ∞ -> zastępujemy największą skończoną wartością
    finite = tree["lambda"][np.isfinite(tree["lambda"])]
    tree["lambda"] = tree["lambda"].where(np.isfinite(tree["lambda"]), finite.max())
    return tree


def plot_hdbscan_condensed_tree(res, title=None):
    """
    Drzewo skondensowane HDBSCAN (icicle plot, jak w pakiecie hdbscan).

    Oś pionowa: λ = 1 / odległość (w dół = większa gęstość). Każda "sopel" to skupisko
    kandydujące: zaczyna się, gdy odrywa się od rodzica, a jego szerokość = liczba zdjęć,
    która maleje, gdy pojedyncze zdjęcia odpadają jako mniej gęste. Kończy się podziałem
    na dwa podskupiska (pozioma kreska) albo rozpadem.
    Pole sopla ≈ stabilność skupiska; HDBSCAN wybiera zestaw skupisk o największej łącznej
    stabilności. Wybrane skupiska = kolorowe (kolory jak w pozostałych wykresach),
    pozostałe = szare. Zdjęcia, które odpadły przed wybranym skupiskiem = szum.
    """
    tree = hdbscan_condensed_tree(res)
    n = len(res.labels)
    root = int(tree["parent"].min())
    is_cl = tree["child"] >= n
    cl_rows, pt_rows = tree[is_cl], tree[~is_cl]
    children = cl_rows.groupby("parent")["child"].apply(list).to_dict()
    birth = dict(zip(cl_rows["child"], cl_rows["lambda"]))
    birth[root] = 0.0
    size = dict(zip(cl_rows["child"], cl_rows["child_size"]))
    size[root] = n
    nodes = [root] + cl_rows["child"].tolist()

    # zdjęcia w każdym skupisku drzewa (bezpośrednio + w podskupiskach), od liści w górę
    points = {c: set(pt_rows.loc[pt_rows["parent"] == c, "child"]) for c in nodes}
    for c in sorted(nodes, reverse=True):  # dzieci mają większe numery niż rodzice
        for ch in children.get(c, []):
            points[c] |= points[ch]

    # które węzły drzewa odpowiadają skupiskom wynikowym: największy Jaccard
    selected = {}
    lab = res.labels.to_numpy()
    for L in sorted(set(lab) - {-1}):
        members = set(np.where(lab == L)[0])
        jac = {c: len(members & points[c]) / len(members | points[c]) for c in nodes}
        selected[max(jac, key=jac.get)] = L

    # układ: każdy węzeł zajmuje przedział o szerokości = jego wielkość; dzieci leżą
    # wewnątrz przedziału rodzica, z równymi odstępami (zdjęcia, które odpadły wcześniej)
    lo = {root: 0.0}
    stack = [root]
    while stack:
        c = stack.pop()
        kids = children.get(c, [])
        if not kids:
            continue
        gap = (size[c] - sum(size[k] for k in kids)) / (len(kids) + 1)
        x = lo[c] + gap
        for k in kids:
            lo[k] = x
            x += size[k] + gap
            stack.append(k)

    fig, ax = plt.subplots(figsize=(13, 6))
    for c in nodes:
        rows = tree[tree["parent"] == c]
        death = rows["lambda"].max() if len(rows) else birth[c]
        drops = np.sort(pt_rows.loc[pt_rows["parent"] == c, "lambda"].to_numpy())
        # szerokość sopla na kolejnych poziomach λ (maleje o każde odpadające zdjęcie)
        ys = np.concatenate([[birth[c]], drops, [death]])
        widths = size[c] - np.concatenate([[0], np.arange(1, len(drops) + 1), [len(drops)]])
        cx = lo[c] + size[c] / 2
        is_sel = c in selected
        ax.fill_betweenx(ys, cx - widths / 2, cx + widths / 2, step="post", linewidth=0,
                         color=cluster_color(selected[c]) if is_sel else "#d4d4d4",
                         alpha=1.0 if is_sel else 0.9, zorder=2 if is_sel else 1)
        kids = children.get(c, [])
        if kids:
            xs = [lo[k] + size[k] / 2 for k in kids]
            ax.hlines(birth[kids[0]], min(xs), max(xs), color="#444444", lw=1, zorder=3)
        if is_sel:
            ax.text(cx, birth[c], f"skupisko {selected[c]}\n(n={(lab == selected[c]).sum()})",
                    ha="center", va="bottom", fontsize=8, color="#222222", zorder=4)

    ax.invert_yaxis()
    ax.set_ylim(tree["lambda"].max() * 1.02, -tree["lambda"].max() * 0.06)
    ax.set_xlim(0, n)
    ax.set_xticks([])
    ax.set_ylabel("λ = 1 / odległość")
    ax.set_xlabel("szerokość = liczba zdjęć w skupisku")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title or f"HDBSCAN: drzewo skondensowane - {res.name} "
                          f"(kolor = wybrane skupisko, szare = odrzucone)")
    fig.tight_layout()
    plt.show()
    return tree


def cluster_crosstab(labels, reference, order=None):
    """Tabela: wiersze = etykiety referencyjne (np. target_emotion), kolumny = skupiska."""
    table = pd.crosstab(reference.reindex(labels.index), labels)
    return table.reindex(order) if order is not None else table


def plot_cluster_profiles(data, cols, labels, title="Profile skupień", figsize=None,
                          stat="mean"):
    """
    Heatmapa: średnia (stat="mean") albo mediana (stat="median") każdej cechy w każdym
    skupisku (wiersz = skupisko, n = wielkość).
    Dla danych standaryzowanych 0 = przeciętne zdjęcie, wartości w jednostkach SD.
    """
    prof = data.loc[labels.index, cols].groupby(labels).agg(stat)
    sizes = labels.value_counts()
    codes = prof.index.tolist()
    prof.index = [f"{'szum' if c == -1 else c} (n={sizes[c]})" for c in prof.index]
    # skala kolorów symetryczna wokół 0, żeby kolor = kierunek odchylenia od średniej
    m = np.nanmax(np.abs(prof.to_numpy()))

    plt.figure(figsize=figsize or (1.5 + 0.7 * len(cols), 2 + 0.6 * len(prof)))
    ax = sns.heatmap(prof, annot=True, fmt=".1f", cmap="coolwarm", vmin=-m, vmax=m,
                     cbar_kws={"shrink": 0.8})
    # pasek z kolorem skupiska po lewej (te same kolory co w pozostałych wykresach);
    # podpisy wierszy przeniesione na pasek
    cax = make_axes_locatable(ax).append_axes("left", size=0.18, pad=0.04)
    cax.imshow(np.array([[to_rgb(cluster_color(c))] for c in codes]), aspect="auto")
    cax.set_xticks([])
    cax.set_yticks(range(len(codes)), prof.index)
    cax.set_ylabel("skupisko")
    for side in cax.spines.values():
        side.set_visible(False)
    ax.set_yticks([])
    ax.set_ylabel("")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()
    return prof


AGREEMENT_METRICS = {"ARI": adjusted_rand_score, "AMI": adjusted_mutual_info_score,
                     "NMI": normalized_mutual_info_score}


def partition_agreement(results, reference=None, reference_name="target_emotion",
                        metrics=("ARI", "AMI", "NMI")):
    """
    Zgodność każdej pary podziałów (wyniki run_clustering / consensus_clustering) oraz
    (gdy podano `reference`) każdego podziału z etykietami referencyjnymi.

    metrics:
      ARI  adjusted Rand: zgodność par zdjęć (czy para jest razem / osobno w obu podziałach);
           0 = jak losowo, 1 = identycznie. Surowa przy różnej liczbie skupisk.
      AMI  adjusted mutual information: ile wiemy o jednym podziale, znając drugi, po korekcie
           na przypadek; 0 = jak losowo, 1 = identycznie. Lepsza przy nierównych skupiskach
           i różnej liczbie skupisk (np. 3 skupiska HDBSCAN vs 7 GMM).
      NMI  normalized mutual information: to samo bez korekty na przypadek (0..1); rośnie
           z liczbą skupisk, więc porównuj ją tylko między podziałami o podobnym k.
    Szum (-1) traktowany jak osobna grupa; porównywane są zdjęcia obecne w obu podziałach.

    Zwraca obiekt z polami:
      matrices      {miara: DataFrame metoda × metoda} (z wierszem / kolumną `reference_name`)
      pairs         tabela: para metod × miary
      vs_reference  tabela: metoda × miary względem `reference` (None bez reference)
    """
    parts = {r.name: r.labels for r in results}
    if reference is not None:
        parts[reference_name] = reference
    names = list(parts)
    matrices = {m: pd.DataFrame(np.eye(len(names)), index=names, columns=names) for m in metrics}
    pairs = {}
    for a, b in combinations(names, 2):
        common = parts[a].dropna().index.intersection(parts[b].dropna().index)
        row = {}
        for m in metrics:
            row[m] = AGREEMENT_METRICS[m](parts[a][common], parts[b][common])
            matrices[m].loc[a, b] = matrices[m].loc[b, a] = row[m]
        pairs[(a, b)] = row

    pairs = pd.DataFrame(pairs).T.rename_axis(["podział A", "podział B"])
    vs_ref = None
    if reference is not None:
        vs_ref = pd.DataFrame({m: matrices[m].loc[[r.name for r in results], reference_name]
                               for m in metrics})
        pairs = pairs.drop(index=reference_name, level="podział B", errors="ignore")
    return SimpleNamespace(matrices=matrices, pairs=pairs, vs_reference=vs_ref,
                           reference_name=reference_name if reference is not None else None)


def plot_agreement_matrices(agr, title=None):
    """
    Heatmapy ARI, AMI i NMI obok siebie (wynik partition_agreement). Wiersz / kolumna
    etykiet referencyjnych (np. target_emotion) jest oddzielona linią.
    """
    metrics = list(agr.matrices)
    n = len(next(iter(agr.matrices.values())))
    size = 1 + 0.5 * n
    # osobna wąska kolumna na wspólny pasek kolorów -> heatmapy mają równe szerokości
    fig, axes = plt.subplots(1, len(metrics) + 1, figsize=(size * len(metrics) + 2.5, size),
                             gridspec_kw={"width_ratios": [1] * len(metrics) + [0.04]})
    for i, (ax, m) in enumerate(zip(axes[:-1], metrics)):
        sns.heatmap(agr.matrices[m], annot=True, fmt=".2f", annot_kws={"fontsize": 7},
                    cmap="viridis", vmin=0, vmax=1, ax=ax, cbar=i == 0, cbar_ax=axes[-1])
        if agr.reference_name is not None:
            ax.axhline(n - 1, color="white", lw=3)
            ax.axvline(n - 1, color="white", lw=3)
        ax.set_title(m)
        ax.tick_params(labelsize=7)
        if i > 0:
            ax.set_yticks([])
    fig.suptitle(title or "Zgodność podziałów: ARI / AMI / NMI")
    fig.tight_layout()
    plt.show()


def plot_partition_agreement(results, metric="ARI", title=None, reference=None,
                             reference_name="target_emotion"):
    """
    Zgodność każdej pary podziałów jedną miarą (heatmapa); metric: "ARI", "AMI" albo "NMI"
    (opis w partition_agreement). reference -> dodatkowy wiersz / kolumna z etykietami.
    Wysoka zgodność różnych metod = struktura nie zależy od założeń jednej metody.
    """
    M = partition_agreement(results, reference, reference_name, metrics=(metric,)).matrices[metric]
    names = M.index

    plt.figure(figsize=(1.5 + 0.8 * len(names), 1 + 0.6 * len(names)))
    sns.heatmap(M, annot=True, fmt=".2f", cmap="viridis", vmin=0, vmax=1, square=True,
                cbar_kws={"shrink": 0.8})
    plt.title(title or f"Zgodność podziałów ({metric})")
    plt.tight_layout()
    plt.show()
    return M


# ---------------------------------------------------------------------------
# Struktura i jakość podziałów
#
# Wspólny układ 2D (PCA, t-SNE, UMAP liczone raz) dla wszystkich metod, żeby wykresy
# różnych algorytmów były porównywalne. Kolory skupisk: cluster_color.
# ---------------------------------------------------------------------------

def embed_2d(data, cols, methods=("pca", "tsne", "umap"), random_state=42, tsne_params=None,
             umap_params=None):
    """
    Rzuty 2D liczone RAZ, do rysowania wszystkich podziałów w tym samym układzie.

    Zwraca {nazwa: DataFrame (zdjęcia × 2 osie)}; nazwy osi PCA zawierają % wariancji.
    tsne_params / umap_params: parametry run_embedding (np. {"perplexity": 50}).
    """
    out = {}
    for m in methods:
        if m == "pca":
            res = run_pca(data, cols, n_components=2, verbose=False)
            sc = res.scores[["PC1", "PC2"]]
            sc.columns = [f"PC{i + 1} ({res.explained.iloc[i]:.1%})" for i in range(2)]
            out["PCA"] = sc
        else:
            params = (tsne_params if m == "tsne" else umap_params) or {}
            res = run_embedding(data, cols, method=m, n_components=2, random_state=random_state,
                                **params)
            out["t-SNE" if m == "tsne" else "UMAP"] = res.scores
    return out


def _labels_trace(xy, values, color_of, customdata, size):
    # punkty pokolorowane wg etykiet; szum / braki pod spodem, potem reszta w losowej
    # kolejności (żadna grupa nie zasłania systematycznie innej) - dlatego jeden ślad
    # na panel, a nie ślad na grupę (plotly rysuje ślady po kolei)
    noise = (values.isna() | (values == -1)).to_numpy()
    rest = np.flatnonzero(~noise)
    o = np.concatenate([np.flatnonzero(noise),
                        rest[np.random.default_rng(0).permutation(len(rest))]])
    return go.Scatter(
        x=xy.iloc[o, 0], y=xy.iloc[o, 1], mode="markers", customdata=customdata[o],
        hovertemplate=HOVER_TEMPLATE, showlegend=False,
        marker=dict(size=np.where(noise[o], size * 0.75, size),
                    color=[NOISE_COLOR if noise[i] else color_of(values.iloc[i]) for i in o],
                    line=dict(color="white", width=0.3)))


def _legend_entry(name, color, legend="legend"):
    # pozycja legendy bez punktów na wykresie (kolory punktów są w jednym śladzie na panel)
    return go.Scatter(x=[None], y=[None], mode="markers", name=name, legend=legend,
                      marker=dict(size=9, color=color), hoverinfo="skip")


def plot_embedding_pairs(emb, res, reference=None, colors=None, order=None, title=None,
                         marker_size=5, images=None):
    """
    Jeden podział w tym samym układzie 2D co wszystkie pozostałe (wynik embed_2d).

    Kolumny = rzuty (PCA, t-SNE, UMAP). Górny wiersz = etykiety referencyjne
    (np. target_emotion, kolory `colors`), dolny = skupiska (kolory cluster_color, szum szary).
    Para obrazków jeden pod drugim pozwala sprawdzić, które kategorie trafiają do którego
    skupiska i gdzie leżą zdjęcia "na granicy".
    Po najechaniu na punkt: nazwa zdjęcia, etykieta i skupisko; images=<folder ze zdjęciami>
    -> także miniatura zdjęcia.
    """
    names = list(emb)
    rows = 2 if reference is not None else 1
    titles = ([f"{n}: etykiety" for n in names] if reference is not None else []) + \
             [f"{n}: skupiska" for n in names]
    fig = make_subplots(rows, len(names), subplot_titles=titles, horizontal_spacing=0.03,
                        vertical_spacing=0.08)
    ref_color = lambda v: colors.get(v, "#cccccc") if colors else "#555555"
    for j, name in enumerate(names, start=1):
        xy = emb[name]
        lab = res.labels.reindex(xy.index)
        info = pd.DataFrame(index=xy.index)
        if reference is not None:
            info["etykieta"] = reference.reindex(xy.index)
        info["skupisko"] = lab.map(lambda c: _cluster_name(int(c)), na_action="ignore")
        cd = _hover_info(info, info.columns)
        if reference is not None:
            fig.add_trace(_labels_trace(xy, info["etykieta"], ref_color, cd, marker_size),
                          row=1, col=j)
        fig.add_trace(_labels_trace(xy, lab, cluster_color, cd, marker_size), row=rows, col=j)
        fig.update_xaxes(title_text=xy.columns[0], title_font_size=10, row=rows, col=j)
        fig.update_yaxes(title_text=xy.columns[1], title_font_size=10, row=rows, col=j)

    # legendy: etykiety przy górnym wierszu, skupiska przy dolnym
    cluster_legend = "legend"
    if reference is not None and colors:
        present = set(reference.dropna())
        for v in [v for v in (order or colors) if v in present]:
            fig.add_trace(_legend_entry(v, colors[v]), row=1, col=1)
        cluster_legend = "legend2"
    sizes = res.labels.value_counts()
    for c in sorted(sizes.index, key=lambda c: (c == -1, c)):
        fig.add_trace(_legend_entry(_cluster_name(c, sizes[c]), cluster_color(c), cluster_legend),
                      row=1, col=1)

    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    fig.update_layout(title=title or res.name, hovermode="closest",
                      width=330 * len(names) + 230, height=330 * rows + 100,
                      legend=dict(y=1, yanchor="top", font_size=10),
                      legend2=dict(y=0.46, yanchor="top", font_size=10))
    _show(fig, images)


def plot_silhouettes(data, cols, results, ncols=3):
    """
    Wykres silhouette dla każdego podziału: każde zdjęcie = poziomy pasek o długości jego
    silhouette, pogrupowane wg skupisk i posortowane malejąco (kolor = skupisko).

    Silhouette zdjęcia: (b − a) / max(a, b), a = średnia odległość od zdjęć z jego skupiska,
    b = od najbliższego innego skupiska. Blisko 1 = dobrze przypisane, około 0 = na granicy,
    < 0 = bliżej innego skupiska (prawdopodobnie źle przypisane).
    Dobre skupisko: szeroki "nóż" daleko w prawo od średniej (linia przerywana), mało
    wartości ujemnych. Szum (-1) pominięty.

    Zwraca tabelę: (metoda, skupisko) -> n, średni silhouette, % ujemnych.
    """
    nrows = int(np.ceil(len(results) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.2 * nrows), squeeze=False)
    rows = {}
    for ax, r in zip(axes.flat, results):
        lab = r.labels[r.labels != -1]
        if lab.nunique() < 2:
            # silhouette wymaga co najmniej 2 skupisk (np. HDBSCAN, który wszystko uznał za szum)
            ax.text(0.5, 0.5, "mniej niż 2 skupiska\n(silhouette nieokreślony)", ha="center",
                    va="center", fontsize=9, color="#333333", transform=ax.transAxes)
            ax.set_title(r.name, fontsize=9)
            ax.set_axis_off()
            continue
        X = data.loc[lab.index, cols].to_numpy()
        sil = pd.Series(silhouette_samples(X, lab.to_numpy()), index=lab.index)
        y = 0
        for c in sorted(lab.unique()):
            v = np.sort(sil[lab == c].to_numpy())[::-1]
            ax.fill_betweenx(np.arange(y, y + len(v)), 0, v, color=cluster_color(c), linewidth=0)
            ax.text(-0.02, y + len(v) / 2, str(c), ha="right", va="center", fontsize=8)
            rows[(r.name, c)] = {"n": len(v), "silhouette": v.mean(),
                                 "% ujemnych": 100 * (v < 0).mean()}
            y += len(v) + 10  # odstęp między skupiskami
        ax.axvline(sil.mean(), color="#222222", ls="--", lw=1)
        noise = 100 * (r.labels == -1).mean()
        ax.set_title(f"{r.name}\nśrednia = {sil.mean():.2f}"
                     + (f", szum {noise:.0f}% pominięty" if noise else ""), fontsize=9)
        ax.set_xlim(-0.4, 1)
        ax.set_yticks([])
        ax.set_xlabel("silhouette")
    for ax in axes.flat[len(results):]:
        ax.set_axis_off()
    fig.tight_layout()
    plt.show()
    return pd.DataFrame(rows).T.rename_axis(["metoda", "skupisko"])


def plot_gmm_membership(data, cols, res, emb, uncertain=0.8, title=None, images=None):
    """
    Prawdopodobieństwa przynależności GMM (wynik run_clustering(method="gmm")).

    GMM przypisuje każdemu zdjęciu prawdopodobieństwo należenia do każdego skupiska.
    Niepewność = 1 − max p (0 = pewne przypisanie, blisko 1 − 1/k = zdjęcie "pomiędzy").
    Górny wiersz: mapy niepewności w układach z embed_2d (ciemniej = bardziej niepewne).
    Dolny: prawdopodobieństwa każdego zdjęcia jako słupek skumulowany (kolor = skupisko),
    zdjęcia pogrupowane wg skupiska i posortowane od najpewniejszych. Kolorowe "wcięcia"
    innych skupisk = zdjęcia dzielone między skupiska.
    Po najechaniu na punkt / słupek: nazwa zdjęcia, skupisko i prawdopodobieństwa;
    images=<folder ze zdjęciami> -> także miniatura zdjęcia.

    uncertain: próg max p, poniżej którego zdjęcie liczymy jako niepewnie przypisane.
    Zwraca obiekt: proba (zdjęcia × skupiska), summary (per skupisko: n, średnie max p,
    % niepewnych).
    """
    lab = res.labels
    X = data.loc[lab.index, cols].to_numpy()
    P = res.model.predict_proba(X)
    # kolumny predict_proba = numery składowych w modelu -> numery skupisk w labels
    # (składowa, która nie wygrała dla żadnego zdjęcia, dostaje kolejny wolny numer)
    nxt = max(res.label_map.values()) + 1
    col_ids = []
    for c in range(P.shape[1]):
        if c in res.label_map:
            col_ids.append(res.label_map[c])
        else:
            col_ids.append(nxt)
            nxt += 1
    P = pd.DataFrame(P, index=lab.index, columns=col_ids).sort_index(axis=1)
    pmax = P.max(axis=1)
    unc = 1 - pmax

    # opis zdjęcia w tooltipie (te same dane na mapach i na słupkach)
    info = pd.DataFrame({"skupisko": lab.map(_cluster_name), "max p": pmax, "niepewność": unc})
    info = info.join(P.rename(columns=lambda c: f"p ({_cluster_name(c)})"))
    cd = pd.DataFrame(_hover_info(info, info.columns), index=lab.index)

    names = list(emb)
    n = len(names)
    fig = make_subplots(2, n, specs=[[{}] * n, [{"colspan": n}] + [None] * (n - 1)],
                        row_heights=[0.57, 0.43], vertical_spacing=0.1, horizontal_spacing=0.03,
                        subplot_titles=[f"{name}: niepewność (1 − max p)" for name in names])
    # najbardziej niepewne na wierzchu
    o = unc.sort_values().index
    for j, name in enumerate(names, start=1):
        xy = emb[name].loc[o]
        fig.add_trace(go.Scatter(
            x=xy.iloc[:, 0], y=xy.iloc[:, 1], mode="markers", customdata=cd.loc[o].to_numpy(),
            hovertemplate=HOVER_TEMPLATE, showlegend=False,
            marker=dict(size=6, color=unc[o], coloraxis="coloraxis",
                        line=dict(color="#bbbbbb", width=0.3))), row=1, col=j)
        fig.update_xaxes(showticklabels=False, row=1, col=j)
        fig.update_yaxes(showticklabels=False, row=1, col=j)

    order_idx = (pd.DataFrame({"c": lab, "p": pmax})
                 .sort_values(["c", "p"], ascending=[True, False]).index)
    x = np.arange(len(order_idx))
    for c in P.columns:
        fig.add_trace(go.Bar(x=x, y=P.loc[order_idx, c], name=_cluster_name(c),
                             marker=dict(color=cluster_color(c), line_width=0),
                             customdata=cd.loc[order_idx].to_numpy(),
                             hovertemplate=HOVER_TEMPLATE), row=2, col=1)
    # granice skupisk
    bounds = np.cumsum(lab.loc[order_idx].value_counts(sort=False).reindex(
        sorted(lab.unique())).to_numpy())
    for b in bounds[:-1]:
        fig.add_vline(x=b - 0.5, line=dict(color="white", width=2), row=2, col=1)
    fig.update_xaxes(range=[-0.5, len(x) - 0.5], showticklabels=False, row=2, col=1,
                     title_text="zdjęcia (pogrupowane wg skupiska, od najpewniejszych)")
    fig.update_yaxes(range=[0, 1], title_text="prawdopodobieństwo", row=2, col=1)
    fig.update_layout(
        title=title or f"GMM: prawdopodobieństwa przynależności - {res.name}",
        barmode="stack", bargap=0, hovermode="closest",
        width=330 * n + 230, height=780,
        coloraxis=dict(colorscale="Reds", cmin=0, cmax=1 - 1 / P.shape[1],
                       colorbar=dict(title="1 − max p", len=0.5, y=1, yanchor="top")),
        legend=dict(y=0, yanchor="bottom", font_size=10, traceorder="normal"))
    _show(fig, images)

    summary = pd.DataFrame({
        "n": lab.value_counts(),
        "średnie max p": pmax.groupby(lab).mean(),
        f"% niepewnych (max p < {uncertain})": 100 * (pmax < uncertain).groupby(lab).mean(),
    }).sort_index().rename_axis("skupisko")
    return SimpleNamespace(proba=P, summary=summary)


def plot_distance_heatmaps(data, cols, results, reference=None, colors=None, order=None,
                           ncols=3, metric="euclidean"):
    """
    Macierz odległości między zdjęciami, uporządkowana wg skupisk każdego podziału.

    Wiersze / kolumny: zdjęcia pogrupowane wg skupiska (szum na końcu), w skupisku w kolejności
    VAT. Ciemne = blisko (jak w VAT). Kwadraty w kolorze skupiska = bloki skupisk na
    przekątnej. Dobry podział: ciemne, jednolite bloki na przekątnej i jasne prostokąty poza
    nimi. Ciemne pasy poza przekątną = skupiska, które leżą blisko siebie (kandydaci do
    połączenia); jaśniejsze pasy wewnątrz bloku = podgrupy (kandydaci do podziału).
    Paski u góry: skupisko i (opcjonalnie) etykieta referencyjna.
    """
    X = _prepare_X(data, cols)
    D = pd.DataFrame(squareform(pdist(X.to_numpy(), metric=metric)), index=X.index,
                     columns=X.index)
    nrows = int(np.ceil(len(results) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 5.6 * nrows), squeeze=False)
    ref_handles = []
    for ax, r in zip(axes.flat, results):
        lab = r.labels
        idx, bounds = [], []
        for c in sorted(lab.unique(), key=lambda c: (c == -1, c)):
            members = lab.index[lab == c]
            # kolejność VAT wewnątrz skupiska: podobne zdjęcia obok siebie
            _, o = vat(D.loc[members, members].to_numpy())
            bounds.append((len(idx), len(members), c))
            idx.extend(members[o])
        ax.imshow(D.loc[idx, idx].to_numpy(), cmap="gray", interpolation="nearest")
        for start, size, c in bounds:
            if c == -1:
                continue
            ax.add_patch(plt.Rectangle((start - 0.5, start - 0.5), size, size, fill=False,
                                       edgecolor=cluster_color(c), lw=1.8))
        ax.set_xticks([])
        ax.set_yticks([])
        div = make_axes_locatable(ax)
        top = _add_strip(div, _strip_rgb(lab[idx], cluster_color), "top", size="3%", pad=0.03)
        if reference is not None:
            rgb, ref_colors, levels = _label_strip(reference.reindex(idx), colors, order)
            top = _add_strip(div, rgb, "top", size="3%", pad=0.02)
            present = set(reference.dropna())
            ref_handles = [Patch(color=ref_colors[v], label=v) for v in levels
                           if v in present and v in ref_colors]
        # tytuł nad najwyższym paskiem
        top.set_title(r.name, fontsize=9, pad=4)
    for ax in axes.flat[len(results):]:
        ax.set_axis_off()
    if ref_handles:
        fig.legend(handles=ref_handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8,
                   title="pasek górny", title_fontsize=8)
    fig.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Porównanie podziałów i profilowanie skupisk
#
# Podział można podać jako wynik run_clustering / consensus_clustering (pola labels, name)
# albo jako Series etykiet (np. df["target_emotion"]).
# ---------------------------------------------------------------------------

def _as_labels(x, name=None):
    # wynik metody albo Series -> (etykiety, nazwa)
    if hasattr(x, "labels"):
        return x.labels, name or x.name
    return x, name or x.name or "podział"


def _sorted_values(values, order=None):
    # kolejność wartości: `order`, potem pozostałe; liczby rosnąco, szum (-1) na końcu
    values = list(pd.unique(pd.Series(list(values)).dropna()))
    first = [v for v in (order or []) if v in values]
    rest = sorted((v for v in values if v not in first), key=lambda v: (v == -1, v))
    return first + rest


def _value_name(v):
    return "szum" if isinstance(v, (int, np.integer)) and v == -1 else str(v)


def _value_color(v, colors=None):
    # kolor wartości: ze słownika `colors` (np. emocje), inaczej kolor skupiska
    if colors is not None:
        return colors.get(v, "#cccccc")
    return cluster_color(v) if isinstance(v, (int, np.integer)) else "#cccccc"


def plot_contingency(a, b, name_a=None, name_b=None, normalize="index", colors_a=None,
                     colors_b=None, order_a=None, order_b=None, title=None):
    """
    Tabela krzyżowa dwóch podziałów jako heatmapa.

    Liczby w komórkach = liczba wspólnych zdjęć. Kolor = odsetek: normalize="index" -> jaka
    część skupiska z wiersza trafia do skupiska z kolumny (wiersze sumują się do 100%),
    "columns" -> skład skupiska z kolumny, None -> kolor wg liczby zdjęć.
    Czytanie: jedna ciemna komórka w wierszu = skupisko przechodzi w całości do jednego
    skupiska drugiej metody; kilka jaśniejszych = skupisko jest dzielone.
    Paski: kolory skupisk (albo `colors_a` / `colors_b`, np. emotion_colors dla etykiet).
    W tytule ARI i AMI obu podziałów. Zwraca tabelę liczebności.
    """
    la, na = _as_labels(a, name_a)
    lb, nb = _as_labels(b, name_b)
    common = la.dropna().index.intersection(lb.dropna().index)
    la, lb = la[common], lb[common]
    ct = pd.crosstab(la, lb)
    ct = ct.reindex(index=_sorted_values(ct.index, order_a),
                    columns=_sorted_values(ct.columns, order_b))

    if normalize == "index":
        shade, cbar_label = 100 * ct.div(ct.sum(axis=1), axis=0), "% wiersza"
    elif normalize == "columns":
        shade, cbar_label = 100 * ct.div(ct.sum(axis=0), axis=1), "% kolumny"
    else:
        shade, cbar_label = ct, "liczba zdjęć"
    annot = ct.astype(str).where(ct > 0, "")

    nr, nc = ct.shape
    fig, ax = plt.subplots(figsize=(2.8 + 0.62 * nc, 1.6 + 0.4 * nr))
    sns.heatmap(shade, annot=annot, fmt="", cmap="Blues", vmin=0,
                vmax=100 if normalize else None, ax=ax, annot_kws={"fontsize": 8},
                cbar_kws={"label": cbar_label, "shrink": 0.8}, linewidths=0.5,
                linecolor="white")
    div = make_axes_locatable(ax)
    # pasek kolumn u góry, pasek wierszy po lewej (podpisy wierszy przeniesione na pasek)
    _add_strip(div, _strip_rgb(ct.columns, lambda v: _value_color(v, colors_b)), "top",
               size=0.15, pad=0.04)
    cax = div.append_axes("left", size=0.15, pad=0.04)
    cax.imshow(np.array([[to_rgb(_value_color(v, colors_a))] for v in ct.index]), aspect="auto")
    cax.set_xticks([])
    cax.set_yticks(range(nr), [f"{_value_name(v)} (n={n})" for v, n in ct.sum(axis=1).items()],
                   fontsize=8)
    cax.set_ylabel(na)
    for side in cax.spines.values():
        side.set_visible(False)
    ax.set_yticks([])
    ax.set_ylabel("")
    ax.set_xticks(np.arange(nc) + 0.5,
                  [f"{_value_name(v)}\n(n={n})" for v, n in ct.sum(axis=0).items()], fontsize=8,
                  rotation=0 if nc <= 8 else 90)
    ax.set_xlabel(nb)
    ari = adjusted_rand_score(la, lb)
    ami = adjusted_mutual_info_score(la, lb)
    fig.suptitle(title or f"{na} × {nb}   (ARI = {ari:.2f}, AMI = {ami:.2f})", fontsize=10)
    fig.tight_layout()
    plt.show()
    return ct


def plot_alluvial(columns, colors=None, order=None, min_flow=1, title=None, figsize=None):
    """
    Diagram aluwialny (Sankey): jak zdjęcia przechodzą między podziałami.

    columns: {nazwa kolumny: podział} w kolejności rysowania, np.
             {"target_emotion": ref, "K-Means k=4": res_km, "HDBSCAN": res_hdb} albo kolejne k
             tej samej metody ({f"k = {k}": etykiety}).
    Kolumna = podział, blok = skupisko (wysokość ∝ liczba zdjęć), wstęga = zdjęcia, które
    w obu sąsiednich podziałach są razem w danej parze skupisk (kolor = skupisko źródłowe).
    Gruba wstęga z jednego bloku do jednego bloku = skupisko przechodzi w całości; wiele
    cienkich = skupisko jest dzielone / przetasowane.
    colors: {nazwa kolumny: {wartość: kolor}} dla kolumn z etykietami (np. emocjami);
            pozostałe kolumny w kolorach skupisk.
    order: {nazwa kolumny: kolejność wartości}.
    min_flow: wstęgi z mniejszą liczbą zdjęć nie są rysowane (ale zajmują miejsce w bloku).
    """
    colors, order = colors or {}, order or {}
    names = list(columns)
    labs = {n: _as_labels(columns[n], n)[0] for n in names}
    common = labs[names[0]].dropna().index
    for n in names[1:]:
        common = common.intersection(labs[n].dropna().index)
    labs = {n: l[common] for n, l in labs.items()}
    N = len(common)
    gap = 0.015 * N
    w = 0.09

    values, blocks = {}, {}
    for n in names:
        values[n] = _sorted_values(set(labs[n]), order.get(n))
        y = 0.0
        for v in values[n]:
            s = int((labs[n] == v).sum())
            blocks[(n, v)] = (y, s)
            y += s + gap

    color_of = lambda n, v: _value_color(v, colors.get(n))
    fig, ax = plt.subplots(figsize=figsize or (3.4 * len(names) + 1.5, 7.5))
    t = np.linspace(0, 1, 60)
    ease = t * t * (3 - 2 * t)  # łagodne przejście (smoothstep)
    for j in range(len(names) - 1):
        a, b = names[j], names[j + 1]
        ct = pd.crosstab(labs[a], labs[b])
        out_off = {v: blocks[(a, v)][0] for v in values[a]}
        in_off = {v: blocks[(b, v)][0] for v in values[b]}
        # pętla źródło -> cel w kolejności bloków: wstęgi wychodzą i wchodzą bez krzyżowania
        # się wewnątrz bloku
        for va in values[a]:
            for vb in values[b]:
                f = int(ct.at[va, vb]) if va in ct.index and vb in ct.columns else 0
                if f == 0:
                    continue
                if f >= min_flow:
                    y0, y1 = out_off[va], in_off[vb]
                    x = (j + w / 2) + (1 - w) * t
                    top = y0 + (y1 - y0) * ease
                    ax.fill_between(x, top, top + f, color=color_of(a, va), alpha=0.45,
                                    linewidth=0)
                out_off[va] += f
                in_off[vb] += f

    for j, n in enumerate(names):
        for v in values[n]:
            y, s = blocks[(n, v)]
            ax.add_patch(plt.Rectangle((j - w / 2, y), w, s, color=color_of(n, v), linewidth=0))
            if s < 0.012 * N:
                continue
            text = f"{_value_name(v)} ({s})"
            if j == 0:
                ax.text(j - w / 2 - 0.03, y + s / 2, text, ha="right", va="center", fontsize=7,
                        color="#222222")
            else:
                ax.text(j + w / 2 + 0.03, y + s / 2, text, ha="left", va="center", fontsize=7,
                        color="#222222")
        ax.text(j, -gap, n, ha="center", va="bottom", fontsize=9, fontweight="bold")

    total = max(blocks[(n, values[n][-1])][0] + blocks[(n, values[n][-1])][1] for n in names)
    ax.set_xlim(-0.75, len(names) - 0.25)
    ax.set_ylim(total + gap, -4 * gap)
    ax.set_axis_off()
    ax.set_title(title or "Przepływ zdjęć między podziałami")
    fig.tight_layout()
    plt.show()


def plot_cluster_sizes(results, title=None):
    """
    Wielkości skupisk: jeden poziomy słupek na podział, segment = skupisko (kolory skupisk,
    szum szary na końcu). Zwraca tabelę: podział × skupisko.
    """
    rows = {}
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(results) + 1.4))
    for i, r in enumerate(results):
        lab, name = _as_labels(r)
        sizes = lab.value_counts()
        left = 0
        for v in _sorted_values(sizes.index):
            s = sizes[v]
            ax.barh(i, s, left=left, height=0.7, color=cluster_color(v), edgecolor="white",
                    linewidth=1)
            if s >= 0.035 * len(lab):
                ax.text(left + s / 2, i, str(s), ha="center", va="center", fontsize=7,
                        color="#111111")
            left += s
        rows[name] = sizes
    table = pd.DataFrame(rows).T.fillna(0).astype(int)
    table = table[_sorted_values(table.columns)]
    ax.set_yticks(range(len(results)), list(rows), fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("liczba zdjęć")
    ax.legend(handles=[Patch(color=cluster_color(c), label=_cluster_name(c))
                       for c in table.columns],
              loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(title or "Wielkości skupisk")
    fig.tight_layout()
    plt.show()
    return table


def profile_table(data, cols, labels, decimals=2):
    """
    Profil skupisk w ORYGINALNYCH jednostkach (podaj nieskalowane dane, np. df).

    Dla każdego skupiska i cechy: n, średnia, SD, mediana, Q1, Q3, IQR (= Q3 − Q1); kolumna
    "wszystkie" = całe dane. Szum (-1) jako osobna grupa.
    Zwraca obiekt z polami:
      long    tabela (skupisko, cecha) × statystyki
      report  cecha × skupisko, tekst "średnia | mediana [Q1–Q3]" (do tabeli w pracy)
    """
    d = data.loc[labels.index, cols]
    groups = [(c, d[labels == c]) for c in _sorted_values(labels.unique())] + [("wszystkie", d)]
    rows = {}
    for c, g in groups:
        for f in cols:
            x = g[f].dropna()
            rows[(c, f)] = {"n": len(x), "średnia": x.mean(), "SD": x.std(),
                            "mediana": x.median(), "Q1": x.quantile(0.25),
                            "Q3": x.quantile(0.75)}
    long = pd.DataFrame(rows).T
    long["IQR"] = long["Q3"] - long["Q1"]
    long.index.names = ["skupisko", "cecha"]

    fmt = f".{decimals}f"
    report = pd.DataFrame({
        f"{_value_name(c)} (n={len(g)})" if c != "wszystkie" else f"wszystkie (n={len(g)})":
            {f: f"{long.at[(c, f), 'średnia']:{fmt}} | {long.at[(c, f), 'mediana']:{fmt}} "
                f"[{long.at[(c, f), 'Q1']:{fmt}}–{long.at[(c, f), 'Q3']:{fmt}}]" for f in cols}
        for c, g in groups
    })
    report.index.name = "średnia | mediana [Q1–Q3]"
    return SimpleNamespace(long=long, report=report)


def _effect_label(value, kind, dfm=1):
    """
    Słowna wielkość efektu:
      eps2  (ε² w Kruskal–Wallis; Tomczak i Tomczak, 2014): 0.01 mały, 0.08 średni, 0.26 duży
      V     (V Craméra; progi Cohena dla w = V·√df*, df* = min(wiersze, kolumny) − 1):
            0.1 mały, 0.3 średni, 0.5 duży
      delta (δ Cliffa; Romano i in., 2006): 0.147 mały, 0.33 średni, 0.474 duży
    """
    if pd.isna(value):
        return ""
    v = abs(value)
    cuts = {"eps2": (0.01, 0.08, 0.26), "delta": (0.147, 0.33, 0.474)}.get(kind)
    if kind == "V":
        v *= np.sqrt(dfm)
        cuts = (0.1, 0.3, 0.5)
    names = ["znikomy", "mały", "średni", "duży"]
    return names[sum(v >= c for c in cuts)]


def _p_report(p):
    # zapis APA: bez zera wiodącego, bardzo małe p jako "< .001"
    return "< .001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def cluster_vs_rest(data, cols, labels, p_adjust="holm"):
    """
    Każde skupisko vs reszta zdjęć (bez szumu), dla każdej cechy: test Manna-Whitneya
    i wielkość efektu δ Cliffa (−1..1: +1 = każde zdjęcie skupiska ma wyższą wartość niż
    każde spoza skupiska, 0 = brak różnicy). Korekta p na wszystkie testy razem.
    Zwraca tabelę (skupisko, cecha) posortowaną wg |δ| w skupisku.
    """
    lab = labels[labels != -1]
    rows = {}
    for c in _sorted_values(lab.unique()):
        inside = lab.index[lab == c]
        outside = lab.index[lab != c]
        for f in cols:
            x, y = data.loc[inside, f].dropna(), data.loc[outside, f].dropna()
            U, p = stats.mannwhitneyu(x, y, alternative="two-sided")
            rows[(c, f)] = {"mediana w skupisku": x.median(), "mediana poza": y.median(),
                            "δ Cliffa": 2 * U / (len(x) * len(y)) - 1, "p": p}
    out = pd.DataFrame(rows).T
    out.index.names = ["skupisko", "cecha"]
    out["p skorygowane"] = _adjust_pvalues(out["p"], p_adjust)
    out["p (raport)"] = out["p skorygowane"].map(_p_report)
    out["efekt"] = out["δ Cliffa"].map(lambda d: _effect_label(d, "delta"))
    out["|δ|"] = out["δ Cliffa"].abs()
    out = (out.sort_values("|δ|", ascending=False)
              .sort_index(level="skupisko", sort_remaining=False)
              .drop(columns="|δ|"))
    return out


def _dist_plot(ax, datasets, positions, colors, kind="violin", alphas=None):
    # rozkłady obok siebie: skrzypce (z medianą) albo pudełka; jeden kolor na rozkład
    alphas = alphas or [0.85] * len(datasets)
    keep = [i for i, d in enumerate(datasets) if len(d) > 1]
    datasets = [datasets[i] for i in keep]
    positions = [positions[i] for i in keep]
    colors = [colors[i] for i in keep]
    alphas = [alphas[i] for i in keep]
    if kind == "violin":
        parts = ax.violinplot(datasets, positions=positions, widths=0.8, showmedians=True,
                              showextrema=False)
        for body, col, a in zip(parts["bodies"], colors, alphas):
            body.set_facecolor(col)
            body.set_edgecolor("none")
            body.set_alpha(a)
        parts["cmedians"].set_color("#111111")
        parts["cmedians"].set_linewidth(1.5)
    else:
        bp = ax.boxplot(datasets, positions=positions, widths=0.6, patch_artist=True,
                        showfliers=False, medianprops={"color": "#111111", "linewidth": 1.5})
        for box, col, a in zip(bp["boxes"], colors, alphas):
            box.set_facecolor(col)
            box.set_alpha(a)
            box.set_edgecolor("#555555")


def plot_top_features(data, cols, labels, n_top=3, kind="violin", p_adjust="holm"):
    """
    Cechy najbardziej wyróżniające każde skupisko (największe |δ Cliffa| skupisko vs reszta,
    cluster_vs_rest), w ORYGINALNYCH jednostkach (podaj nieskalowane dane).

    Wiersz = skupisko, kolumna = jego k-ta najbardziej wyróżniająca cecha. Na każdym wykresie
    rozkład tej cechy we wszystkich skupiskach: skupisko z wiersza w swoim kolorze, pozostałe
    jasnoszare. kind: "violin" albo "box".
    Zwraca obiekt: top (n_top cech na skupisko), all (pełna tabela cluster_vs_rest).
    """
    vs = cluster_vs_rest(data, cols, labels, p_adjust)
    clusters = _sorted_values(labels[labels != -1].unique())
    top = vs.groupby(level="skupisko", sort=False).head(n_top)
    all_cl = _sorted_values(labels.unique())

    fig, axes = plt.subplots(len(clusters), n_top, figsize=(3.4 * n_top, 2.4 * len(clusters)),
                             squeeze=False)
    for i, c in enumerate(clusters):
        feats = top.loc[c].index.tolist()
        for j, f in enumerate(feats):
            ax = axes[i, j]
            datasets = [data.loc[labels.index[labels == g], f].dropna().to_numpy() for g in all_cl]
            cols_ = [cluster_color(g) if g == c else "#d4d4d4" for g in all_cl]
            _dist_plot(ax, datasets, list(range(len(all_cl))), cols_, kind)
            ax.set_xticks(range(len(all_cl)), [_value_name(g) for g in all_cl], fontsize=7)
            d = top.at[(c, f), "δ Cliffa"]
            ax.set_title(f"{f}\nδ = {d:+.2f} ({top.at[(c, f), 'efekt']})", fontsize=8)
            ax.tick_params(axis="y", labelsize=7)
        axes[i, 0].set_ylabel(_cluster_name(c, int((labels == c).sum())), fontsize=8)
    fig.suptitle("Cechy najbardziej wyróżniające skupiska (oryginalne jednostki; "
                 "δ Cliffa: skupisko vs reszta)", fontsize=10)
    fig.tight_layout()
    plt.show()
    return SimpleNamespace(top=top, all=vs)


def plot_cluster_fingerprints(data, cols, labels, kind="parallel", title=None):
    """
    "Odcisk palca" skupiska: mediana każdej cechy w skupisku.

    kind="parallel": współrzędne równoległe - oś X = cechy, linia = mediana skupiska, pasmo
                     = IQR (Q1–Q3), szara przerywana = mediana wszystkich zdjęć.
    kind="radar":    wykres radarowy dla każdego skupiska osobno (te same skale), szary
                     przerywany wielokąt = mediana wszystkich zdjęć.
    Najlepiej podawać dane standaryzowane (np. X_clu): wtedy 0 = przeciętne zdjęcie,
    a cechy o różnych skalach są porównywalne. Szum pominięty.
    """
    lab = labels[labels != -1]
    d = data.loc[lab.index, cols]
    clusters = _sorted_values(lab.unique())
    g = d.groupby(lab)
    med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
    overall = data.loc[labels.index, cols].median()
    names = [c.removesuffix("_mean") for c in cols]
    sizes = lab.value_counts()

    if kind == "parallel":
        fig, ax = plt.subplots(figsize=(1.5 + 0.85 * len(cols), 5))
        x = np.arange(len(cols))
        ax.plot(x, overall, ls="--", color="#888888", lw=1.2, label="wszystkie zdjęcia (mediana)")
        for c in clusters:
            ax.fill_between(x, q1.loc[c], q3.loc[c], color=cluster_color(c), alpha=0.15,
                            linewidth=0)
            ax.plot(x, med.loc[c], "o-", color=cluster_color(c), lw=2, ms=5,
                    label=_cluster_name(c, sizes[c]))
        ax.set_xticks(x, names, rotation=45, ha="right")
        ax.set_ylabel("mediana (pasmo: Q1–Q3)")
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title(title or "Profile skupisk: współrzędne równoległe")
    elif kind == "radar":
        angles = np.linspace(0, 2 * np.pi, len(cols), endpoint=False)
        loop = lambda v: np.append(np.asarray(v, dtype=float), v[0])
        a_loop = np.append(angles, angles[0])
        lo = min(med.min().min(), overall.min())
        hi = max(med.max().max(), overall.max())
        pad = 0.1 * (hi - lo)
        fig, axes = plt.subplots(1, len(clusters), figsize=(3.6 * len(clusters), 4),
                                 subplot_kw={"projection": "polar"}, squeeze=False)
        for ax, c in zip(axes[0], clusters):
            ax.plot(a_loop, loop(overall.to_numpy()), ls="--", color="#888888", lw=1)
            ax.plot(a_loop, loop(med.loc[c].to_numpy()), color=cluster_color(c), lw=2)
            ax.fill(a_loop, loop(med.loc[c].to_numpy()), color=cluster_color(c), alpha=0.25)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xticks(angles, names, fontsize=7)
            ax.tick_params(axis="y", labelsize=6)
            ax.set_title(_cluster_name(c, sizes[c]), fontsize=9, pad=14)
        fig.suptitle(title or "Profile skupisk: wykresy radarowe (mediany; szary = wszystkie)",
                     fontsize=10)
    else:
        raise ValueError("kind: 'parallel' albo 'radar'")
    fig.tight_layout()
    plt.show()


def plot_heldout_profiles(data, labels, numeric=None, categorical=None, colors=None, order=None,
                          kind="box", ncols=4):
    """
    Rozkłady zmiennych NIEUŻYTYCH w klasteryzacji (held-out) w każdym skupisku.

    numeric: zmienne liczbowe -> pudełka / skrzypce dla każdego skupiska (kolory skupisk).
    categorical: zmienne kategorialne -> słupki 100%: skład każdego skupiska.
    colors: {zmienna: {kategoria: kolor}} (np. {"target_emotion": emotion_colors});
            pozostałe kategorie w kolorach domyślnych.
    order: {zmienna: kolejność kategorii}.
    Zmienne held-out pozwalają sprawdzić, czy skupiska różnią się czymś więcej niż cechami,
    na których je zbudowano (np. walencją, intensywnością, odsetkiem zdjęć AI).
    Zwraca {zmienna kategorialna: tabela % (skupisko × kategoria)}.
    """
    colors, order = colors or {}, order or {}
    clusters = _sorted_values(labels.unique())
    xt = [_value_name(c) for c in clusters]
    if numeric:
        nrows = int(np.ceil(len(numeric) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 2.8 * nrows), squeeze=False)
        for ax, f in zip(axes.flat, numeric):
            datasets = [data.loc[labels.index[labels == c], f].dropna().to_numpy() for c in clusters]
            _dist_plot(ax, datasets, list(range(len(clusters))),
                       [cluster_color(c) for c in clusters], kind)
            ax.set_xticks(range(len(clusters)), xt, fontsize=7)
            ax.set_title(f, fontsize=9)
            ax.tick_params(axis="y", labelsize=7)
        for ax in axes.flat[len(numeric):]:
            ax.set_axis_off()
        fig.suptitle("Zmienne held-out (liczbowe) w skupiskach", fontsize=10)
        fig.tight_layout()
        plt.show()

    shares = {}
    if categorical:
        fig, axes = plt.subplots(len(categorical), 1, figsize=(10, 1.1 + 0.45 * len(clusters))
                                 if len(categorical) == 1 else
                                 (10, (1.1 + 0.45 * len(clusters)) * len(categorical)),
                                 squeeze=False)
        for ax, f in zip(axes[:, 0], categorical):
            ct = pd.crosstab(labels, data.loc[labels.index, f].astype(str)
                             .where(data.loc[labels.index, f].notna(), "brak"))
            ct = ct.reindex(index=clusters, columns=_sorted_values(ct.columns, order.get(f)))
            pct = 100 * ct.div(ct.sum(axis=1), axis=0)
            shares[f] = pct
            cmap = colors.get(f) or dict(zip(pct.columns, sns.color_palette(
                "tab10" if len(pct.columns) <= 10 else "tab20", len(pct.columns))))
            left = np.zeros(len(pct))
            for cat in pct.columns:
                ax.barh(range(len(pct)), pct[cat], left=left, color=cmap.get(cat, "#cccccc"),
                        edgecolor="white", linewidth=0.8, height=0.75, label=cat)
                left += pct[cat].to_numpy()
            ax.set_yticks(range(len(pct)), [f"{_value_name(c)} (n={int(ct.loc[c].sum())})"
                                            for c in clusters], fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xlabel("% zdjęć w skupisku")
            ax.set_title(f, fontsize=9)
            ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5),
                      ncol=1 if len(pct.columns) <= 12 else 2)
        fig.suptitle("Zmienne held-out (kategorialne): skład skupisk", fontsize=10)
        fig.tight_layout()
        plt.show()
    return shares


def cluster_tests(data, labels, numeric=None, categorical=None, clustering_cols=None,
                  p_adjust="holm", include_noise=False):
    """
    Testy różnic między skupiskami + wielkości efektu, z korektą na wielokrotne porównania
    (wszystkie testy z tabeli razem).

    numeric:     test Kruskala–Wallisa; efekt ε² = H / (n − 1) (0..1, część zmienności rang
                 wyjaśniona przez skupiska).
    categorical: test χ² niezależności (skupisko × kategoria); efekt V Craméra (0..1).
                 Kolumna "% E < 5": odsetek komórek z liczebnością oczekiwaną < 5 (gdy duży,
                 χ² jest niedokładny).
    clustering_cols: cechy użyte do klasteryzacji -> kolumna "rola".

    UWAGA: p-wartości są zbyt optymistyczne. Skupiska zbudowano tak, żeby się różniły (dla
    cech klasteryzacji test jest z definicji "istotny" - to błędne koło), a zdjęcia z jednej
    rodziny nie są niezależne. Raportuj przede wszystkim wielkości efektu; p traktuj
    opisowo. Najbardziej informatywne są zmienne held-out.
    """
    lab = labels if include_noise else labels[labels != -1]
    clusters = _sorted_values(lab.unique())
    clustering_cols = set(clustering_cols or [])
    rows = {}
    for f in numeric or []:
        groups = [data.loc[lab.index[lab == c], f].dropna() for c in clusters]
        H, p = stats.kruskal(*groups)
        n = sum(len(x) for x in groups)
        eps2 = H / (n - 1)
        rows[f] = {"rola": "cecha klasteryzacji" if f in clustering_cols else "held-out",
                   "test": "Kruskal–Wallis", "statystyka": H, "df": len(groups) - 1, "n": n,
                   "p": p, "miara efektu": "ε²", "efekt": eps2,
                   "wielkość efektu": _effect_label(eps2, "eps2")}
    for f in categorical or []:
        x = data.loc[lab.index, f]
        ct = pd.crosstab(lab[x.notna()], x.dropna().astype(str))
        ct = ct.loc[ct.sum(axis=1) > 0, ct.sum(axis=0) > 0]
        chi2, p, dof, expected = stats.chi2_contingency(ct)
        dfm = min(ct.shape) - 1
        V = np.sqrt(chi2 / (ct.to_numpy().sum() * dfm))
        rows[f] = {"rola": "cecha klasteryzacji" if f in clustering_cols else "held-out",
                   "test": "χ²", "statystyka": chi2, "df": dof, "n": int(ct.to_numpy().sum()),
                   "p": p, "miara efektu": "V Craméra", "efekt": V,
                   "wielkość efektu": _effect_label(V, "V", dfm),
                   "% E < 5": 100 * (expected < 5).mean()}
    out = pd.DataFrame(rows).T
    num = ["statystyka", "p", "efekt"] + (["% E < 5"] if categorical else [])
    out[num] = out[num].astype(float)
    out[["df", "n"]] = out[["df", "n"]].astype(int)
    out["p skorygowane"] = _adjust_pvalues(out["p"], p_adjust)
    out["p (raport)"] = out["p skorygowane"].map(_p_report)
    out.index.name = "zmienna"
    cols = ["rola", "test", "statystyka", "df", "n", "p", "p skorygowane", "p (raport)",
            "miara efektu", "efekt", "wielkość efektu"] + (["% E < 5"] if categorical else [])
    return out[cols]


# ---------------------------------------------------------------------------
# Stabilność i konsensus klasteryzacji
#
# Skupisko jest wiarygodne, jeśli pojawia się ponownie, gdy (1) zmienimy próbę
# (subsampling / bootstrap), (2) zmienimy ziarno losowania, (3) zmienimy algorytm.
# ---------------------------------------------------------------------------

def _jaccard_verdict(j):
    # progi Henniga (2007, pakiet fpc): < 0.6 nie ufać; 0.6–0.75 wzorzec, ale granice
    # niepewne; ≥ 0.75 stabilne; ≥ 0.85 bardzo stabilne
    if pd.isna(j):
        return ""
    if j >= 0.85:
        return "bardzo stabilne"
    if j >= 0.75:
        return "stabilne"
    if j >= 0.6:
        return "wzorzec (granice niepewne)"
    return "NIESTABILNE"


def _best_jaccard(ref_labels, new_labels):
    """
    Dla każdego skupiska z ref_labels: największy Jaccard |A ∩ B| / |A ∪ B| z którymkolwiek
    skupiskiem new_labels (bez szumu), na punktach obecnych w obu podziałach.
    Zwraca {skupisko ref: (jaccard, numer dopasowanego skupiska new)}.
    """
    common = ref_labels.index.intersection(new_labels.index)
    r, n = ref_labels[common], new_labels[common]
    new_sets = {c: set(n.index[n == c]) for c in n.unique() if c != -1}
    out = {}
    for c in sorted(r.unique()):
        if c == -1:  # szum nie jest skupiskiem
            continue
        members = set(r.index[r == c])
        scores = {c2: len(members & s) / len(members | s) for c2, s in new_sets.items()}
        # brak skupisk w nowym podziale (same punkty szumu) -> skupisko "rozpadło się"
        best = max(scores, key=scores.get) if scores else None
        out[c] = (scores[best] if scores else 0.0, best)
    return out


def bootstrap_stability(data, cols, spec, n_resamples=100, scheme="subsample", frac=0.8,
                        random_state=0):
    """
    Stabilność jednej metody względem zmiany próby.

    1. Podział referencyjny = run_clustering na pełnych danych.
    2. n_resamples razy: losujemy próbę i klasteryzujemy ją od nowa tą samą metodą.
    3. Porównujemy nowy podział z referencyjnym na zdjęciach obecnych w próbie:
       - ARI całego podziału (1 = identyczny),
       - dla każdego skupiska referencyjnego: Jaccard z najlepiej pasującym nowym skupiskiem
         (Hennig, 2007). Średni Jaccard < 0.6 = skupisko podejrzane.

    spec: parametry run_clustering, np. {"method": "kmeans", "n_clusters": 4}.
    scheme: "subsample" (domyślnie) - frac danych bez zwracania; "bootstrap" - n zdjęć ze
            zwracaniem (duplikaty sztucznie zagęszczają dane, co zaburza metody gęstościowe).
            Przy subsamplingu gęstość spada o (1 − frac), więc DBSCAN / OPTICS ze stałym
            eps / min_samples oznaczają trochę więcej szumu - test jest dla nich surowszy.

    Zwraca obiekt z polami: name, reference (wynik run_clustering), ari (n_resamples),
    jaccard (DataFrame: próba × skupisko), clusters (podsumowanie skupisk), partitions
    (lista podziałów prób - do coassociation).
    """
    X = data[cols].dropna()
    ref = run_clustering(X, cols, random_state=random_state, **spec)
    rng = np.random.default_rng(random_state)
    n = len(X)

    aris, jac_rows, partitions = [], [], []
    for b in range(n_resamples):
        if scheme == "subsample":
            idx = np.sort(rng.choice(n, size=int(frac * n), replace=False))
        elif scheme == "bootstrap":
            idx = rng.choice(n, size=n, replace=True)
        else:
            raise ValueError(f"Nieznany schemat: {scheme}")

        # inne ziarno dla każdej próby -> zmienność próby i inicjalizacji razem
        lab = run_clustering(X.iloc[idx], cols, random_state=random_state + b + 1, **spec).labels
        # przy bootstrapie zdjęcie może wystąpić kilka razy -> jedna etykieta na zdjęcie
        lab = lab[~lab.index.duplicated()]
        partitions.append(lab)

        aris.append(adjusted_rand_score(ref.labels[lab.index], lab))
        jac_rows.append({c: j for c, (j, _) in _best_jaccard(ref.labels, lab).items()})

    jac = pd.DataFrame(jac_rows).rename_axis(columns="skupisko")
    clusters = pd.DataFrame({
        "n": ref.labels.value_counts().reindex(jac.columns),
        "jaccard_mean": jac.mean(),
        "jaccard_sd": jac.std(),
        # odsetek prób, w których skupisko się "rozpadło" (Jaccard < 0.5, jak w fpc)
        "rozpad %": 100 * (jac < 0.5).mean(),
    })
    clusters["ocena"] = clusters["jaccard_mean"].map(_jaccard_verdict)
    return SimpleNamespace(name=ref.name, reference=ref, ari=np.array(aris), jaccard=jac,
                           clusters=clusters, partitions=partitions, scheme=scheme)


def seed_stability(data, cols, spec, seeds=range(10)):
    """
    Stabilność względem ziarna losowania: ta sama metoda i dane, różne random_state.

    Zwraca obiekt: ari (ARI każdej pary uruchomień), mean, min, runs (podziały).
    Metody deterministyczne (hierarchiczne, HDBSCAN, DBSCAN, OPTICS) dają zawsze ARI = 1.
    """
    runs = [run_clustering(data, cols, random_state=s, **spec).labels for s in seeds]
    ari = np.array([adjusted_rand_score(a, b) for a, b in combinations(runs, 2)])
    return SimpleNamespace(ari=ari, mean=ari.mean(), min=ari.min(), runs=runs)


def cluster_stability(data, cols, specs, n_resamples=100, scheme="subsample", frac=0.8,
                      seeds=range(10), random_state=0):
    """
    bootstrap_stability + seed_stability dla wielu metod naraz.

    specs: {etykieta: parametry run_clustering}, np.
           {"K-Means k=4": {"method": "kmeans", "n_clusters": 4}}
    Zwraca obiekt z polami:
        summary   - wiersz na metodę: ARI prób (średnia, SD, 5. percentyl), ARI ziaren,
                    najmniejszy średni Jaccard skupiska, liczba skupisk < 0.6
        clusters  - wiersz na (metoda, skupisko): n, Jaccard (średnia, SD), rozpad %, ocena
        details   - {etykieta: wynik bootstrap_stability (z polem .seeds)}
    """
    details, rows, tables = {}, {}, []
    for label, spec in specs.items():
        bs = bootstrap_stability(data, cols, spec, n_resamples, scheme, frac, random_state)
        bs.seeds = seed_stability(data, cols, spec, seeds)
        details[label] = bs

        c = bs.clusters
        rows[label] = {
            "skupiska": len(c),
            "szum %": 100 * (bs.reference.labels == -1).mean(),
            "ARI prób: średnia": bs.ari.mean(),
            "ARI prób: SD": bs.ari.std(ddof=1),
            # 5. percentyl = "gorszy przypadek" - jak bardzo podział potrafi się zmienić
            "ARI prób: 5. perc.": np.percentile(bs.ari, 5),
            "ARI ziaren: średnia": bs.seeds.mean,
            "ARI ziaren: min": bs.seeds.min,
            "min Jaccard": c["jaccard_mean"].min(),
            "skupiska < 0.6": int((c["jaccard_mean"] < 0.6).sum()),
        }
        # MultiIndex (metoda, skupisko) -> jedna tabela dla wszystkich metod
        tables.append(pd.concat({label: c}, names=["metoda", "skupisko"]))

    return SimpleNamespace(summary=pd.DataFrame(rows).T, clusters=pd.concat(tables),
                           details=details, scheme=scheme, n_resamples=n_resamples)


def plot_stability(stab, title=""):
    """Rozkład ARI prób (pudełka) i średni Jaccard każdego skupiska (słupki ± SD)."""
    labels = list(stab.details)
    c = stab.clusters
    fig, axes = plt.subplots(1, 2, figsize=(15, max(4, 0.3 * len(c) + 1)),
                             gridspec_kw={"width_ratios": [1, 1.3]})

    ax = axes[0]
    # pudełko = rozkład ARI ze wszystkich prób danej metody; vert=False -> nazwy czytelne
    ax.boxplot([stab.details[l].ari for l in labels], orientation="horizontal", tick_labels=labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("ARI z podziałem referencyjnym")
    ax.set_title(f"Stabilność podziału ({stab.n_resamples} prób, {stab.scheme})")

    ax = axes[1]
    names = [f"{m} | {k} (n={int(c.loc[(m, k), 'n'])})" for m, k in c.index]
    # kolor = skupisko (jak w pozostałych wykresach); ocena wg progów Henniga jako tekst
    y = np.arange(len(c))
    ax.barh(y, c["jaccard_mean"], xerr=c["jaccard_sd"],
            color=[cluster_color(k) for _, k in c.index], capsize=2, height=0.75)
    for yi, j, sd in zip(y, c["jaccard_mean"], c["jaccard_sd"].fillna(0)):
        if j < 0.6:
            ax.text(j + sd + 0.02, yi, "nie ufać", va="center", fontsize=7, color="#222222",
                    fontweight="bold")
    ax.set_yticks(y, names, fontsize=7)
    ax.invert_yaxis()
    ax.axvline(0.6, color="#222222", ls="--", lw=1, label="0.6 (poniżej: nie ufać)")
    ax.axvline(0.75, color="#222222", ls=":", lw=1, label="0.75 (stabilne)")
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("średni Jaccard (± SD)")
    ax.set_title("Stabilność skupisk")
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_cluster_stability_bars(stab, ncols=4, title=None):
    """
    Stabilność skupisk: osobny wykres słupkowy dla każdej metody (wynik cluster_stability).

    Słupek = skupisko (kolor jak we wszystkich wykresach, więc to samo skupisko w różnych
    metodach łatwo porównać), wysokość = średni Jaccard z subsamplingu ± SD. Linie: progi
    Henniga 0.6 (poniżej: nie ufać) i 0.75 (stabilne). Pod słupkiem: numer, wielkość
    i odsetek prób, w których skupisko się rozpadło (Jaccard < 0.5).
    """
    c = stab.clusters
    methods = list(stab.details)
    nrows = int(np.ceil(len(methods) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.4 * nrows), squeeze=False,
                             sharey=True)
    for ax, m in zip(axes.flat, methods):
        if m not in c.index.get_level_values("metoda"):
            # metoda bez skupisk (np. HDBSCAN, który wszystko uznał za szum)
            ax.text(0.5, 0.5, "brak skupisk\n(sam szum)", ha="center", va="center", fontsize=9,
                    color="#333333", transform=ax.transAxes)
            ax.set_title(m, fontsize=9)
            ax.set_xticks([])
            continue
        t = c.loc[m]
        x = np.arange(len(t))
        ax.bar(x, t["jaccard_mean"], yerr=t["jaccard_sd"], capsize=3, width=0.7,
               color=[cluster_color(k) for k in t.index])
        ax.axhline(0.6, color="#222222", ls="--", lw=1)
        ax.axhline(0.75, color="#222222", ls=":", lw=1)
        ax.set_xticks(x, [f"{k}\nn={int(row['n'])}\nrozpad {row['rozpad %']:.0f}%"
                          for k, row in t.iterrows()], fontsize=7)
        ax.set_ylim(0, 1.1)
        ax.set_title(m, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("średni Jaccard (± SD)")
    for ax in axes.flat[len(methods):]:
        ax.set_axis_off()
    fig.suptitle(title or "Stabilność skupisk (linie: 0.6 nie ufać, 0.75 stabilne)")
    fig.tight_layout()
    plt.show()


def coassociation(partitions, index):
    """
    Macierz współprzypisania: M[i, j] = odsetek podziałów, w których zdjęcia i oraz j trafiły
    do TEGO SAMEGO skupiska, spośród podziałów, w których oba były obecne.

    partitions: lista Series z etykietami (mogą obejmować część zdjęć, np. próby z
                bootstrap_stability). Szum (-1) nie jest wspólnym skupiskiem.
    index: wszystkie zdjęcia (kolejność wierszy / kolumn macierzy).
    """
    index = pd.Index(index)
    n = len(index)
    together = np.zeros((n, n))
    present = np.zeros((n, n))
    for lab in partitions:
        # pozycje zdjęć tego podziału w pełnej macierzy
        ii = index.get_indexer(lab.index)
        v = lab.to_numpy()
        # np.ix_ -> blok macierzy dla zdjęć obecnych w tym podziale
        present[np.ix_(ii, ii)] += 1
        together[np.ix_(ii, ii)] += (v[:, None] == v[None, :]) & (v[:, None] != -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        M = np.where(present > 0, together / present, 0.0)
    np.fill_diagonal(M, 1.0)
    return pd.DataFrame(M, index=index, columns=index)


def consensus_clustering(M, n_clusters=None, threshold=0.5, min_size=10, align_to=None):
    """
    Podział konsensusowy z macierzy współprzypisania (evidence accumulation, Fred & Jain, 2005).

    Odległość = 1 − współprzypisanie; klasteryzacja hierarchiczna z average linkage.
    n_clusters: liczba skupień; None -> cięcie na progu `threshold`: łączone są grupy, które
                średnio były w tym samym skupisku w więcej niż threshold podziałów (0.5 = w
                większości) - liczba skupień wynika wtedy z danych.
    min_size: grupy mniejsze od min_size -> -1 (zdjęcia bez stałego przydziału).
    align_to: podział odniesienia -> te same numery / kolory skupisk co w innych metodach.

    Zwraca obiekt z polami: labels, membership (średnie współprzypisanie zdjęcia z resztą
    jego skupiska: 1 = zawsze razem; niskie = zdjęcie "na granicy"), linkage, name.
    """
    D = 1 - M.to_numpy()
    np.fill_diagonal(D, 0)
    # squareform: pełna macierz -> wektor odległości wymagany przez linkage
    Z = linkage(squareform(D, checks=False), method="average")
    if n_clusters is not None:
        raw = fcluster(Z, n_clusters, criterion="maxclust")
    else:
        raw = fcluster(Z, t=1 - threshold, criterion="distance")
    labels = pd.Series(raw, index=M.index, name="cluster")

    sizes = labels.value_counts()
    labels[labels.isin(sizes.index[sizes < min_size])] = -1
    labels = _relabel_by_size(labels)
    if align_to is not None:
        labels = align_labels(labels, align_to)

    # siła przynależności: średnia M z pozostałymi członkami tego samego skupiska
    Mv = M.to_numpy()
    lab = labels.to_numpy()
    membership = np.full(len(lab), np.nan)
    for c in np.unique(lab[lab != -1]):
        idx = np.where(lab == c)[0]
        block = Mv[np.ix_(idx, idx)]
        membership[idx] = (block.sum(axis=1) - 1) / max(len(idx) - 1, 1)  # bez przekątnej

    detail = f"k={n_clusters}" if n_clusters is not None else f"próg={threshold}"
    return SimpleNamespace(labels=labels, membership=pd.Series(membership, index=M.index),
                           linkage=Z, name=f"konsensus ({detail})")


def _label_strip(lab, colors=None, levels=None):
    # pasek kolorów: jeden wiersz pikseli RGB w kolejności `lab`; brak koloru / NaN -> szary
    levels = list(levels or (colors.keys() if colors else pd.unique(lab.dropna())))
    if colors is None:
        colors = dict(zip(levels, sns.color_palette("tab10" if len(levels) <= 10 else "tab20",
                                                    len(levels))))
    return np.array([[to_rgb(colors.get(v, "#cccccc")) for v in lab]]), colors, levels


def plot_coassociation(M, labels, reference=None, colors=None, order=None,
                       title="Macierz współprzypisania"):
    """
    Heatmapa macierzy współprzypisania, zdjęcia ułożone wg skupisk konsensusu
    (a w skupisku wg `reference`). Jasny kwadrat = grupa zdjęć prawie zawsze razem.
    Paski u góry: skupisko konsensusu i (opcjonalnie) etykieta referencyjna.
    """
    # sortowanie: skupisko (szum na końcu), potem kategoria referencyjna
    key = pd.DataFrame({"c": labels.replace(-1, labels.max() + 1)})
    if reference is not None:
        ref_order = {v: i for i, v in enumerate(order or pd.unique(reference.dropna()))}
        key["r"] = reference.reindex(labels.index).map(ref_order)
    idx = key.sort_values(list(key.columns)).index

    fig, ax = plt.subplots(figsize=(8, 7.5))
    im = ax.imshow(M.loc[idx, idx].to_numpy(), cmap="viridis", vmin=0, vmax=1,
                   interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.7, label="odsetek podziałów z tym samym skupiskiem")

    divider = make_axes_locatable(ax)
    # kolejność dokładania: każdy append_axes("top") ląduje nad poprzednim
    # pasek skupisk w kolorach cluster_color (jak we wszystkich wykresach)
    top = _add_strip(divider, _strip_rgb(labels[idx], cluster_color), "top", size="3%", pad=0.05)
    handles = _cluster_handles(labels)
    if reference is not None:
        strip_r, cmap_r, levels_r = _label_strip(reference.reindex(idx), colors, order)
        top2 = divider.append_axes("top", size="3%", pad=0.03)
        top2.imshow(strip_r, aspect="auto", interpolation="nearest")
        top2.set_axis_off()
        handles += [Patch(color=cmap_r[v], label=v) for v in levels_r if v in cmap_r]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=7)
    top.set_title(title, pad=24 if reference is not None else 6)
    plt.show()


def core_structure(anchor, solutions, min_jaccard=0.5, min_solutions=None, reference=None):
    """
    Rdzeń struktury: grupy, które pojawiają się w kilku różnych algorytmach.

    anchor: podział, którego skupiska sprawdzamy (np. consensus_clustering).
    solutions: najlepsze podziały z każdej rodziny metod (wyniki run_clustering).
    Dla każdego skupiska `anchor` szukamy najlepiej pasującego skupiska w każdym podziale
    (Jaccard). Skupisko jest dopasowane, gdy Jaccard ≥ min_jaccard. Grupa należy do
    rdzenia, gdy jest dopasowana w co najmniej min_solutions podziałach (domyślnie we
    wszystkich). Zdjęcia rdzenia = część wspólna skupiska anchor i wszystkich dopasowanych.

    reference: np. target_emotion -> kolumna ze składem rdzenia (3 najczęstsze kategorie).
    Zwraca obiekt: table (wiersz = skupisko anchor), labels (rdzeń; -1 = poza rdzeniem), name.
    """
    min_solutions = min_solutions or len(solutions)
    matches = {s.name: _best_jaccard(anchor.labels, s.labels) for s in solutions}
    core = pd.Series(-1, index=anchor.labels.index, name="core")

    rows = {}
    for c in sorted(set(anchor.labels) - {-1}):
        members = set(anchor.labels.index[anchor.labels == c])
        row, core_members, n_matched = {"n": len(members)}, set(members), 0
        for s in solutions:
            j, best = matches[s.name][c]
            row[s.name] = j
            if j >= min_jaccard:
                n_matched += 1
                # część wspólna z dopasowanym skupiskiem tej metody
                core_members &= set(s.labels.index[s.labels == best])
        row["dopasowane"] = f"{n_matched}/{len(solutions)}"
        is_core = n_matched >= min_solutions
        row["rdzeń?"] = is_core
        row["n rdzenia"] = len(core_members) if is_core else 0
        if is_core:
            core[list(core_members)] = c
            if reference is not None:
                top = reference.reindex(list(core_members)).value_counts().head(3)
                row["skład rdzenia"] = ", ".join(f"{k} {v}" for k, v in top.items())
        rows[c] = row

    table = pd.DataFrame(rows).T.rename_axis("skupisko")
    return SimpleNamespace(table=table, labels=core, name="rdzeń")


def assignment_instability(partitions, reference):
    """
    Jak często każde zdjęcie trafia do innej grupy niż w podziale odniesienia.

    partitions: lista Series z etykietami (mogą obejmować część zdjęć, np. próby
                z bootstrap_stability).
    reference: podział odniesienia (np. consensus_clustering(...).labels).
    Każdy podział jest najpierw dopasowany do `reference` (align_labels), więc "ta sama
    grupa" = ten sam numer. Zdjęcie liczymy tylko w podziałach, w których było obecne.

    Zwraca DataFrame (wiersz = zdjęcie, od najczęściej zmieniających grupę):
      grupa                    grupa w `reference` (-1 = bez stałego przydziału)
      n podziałów              w ilu podziałach zdjęcie było obecne
      % w innej grupie         odsetek podziałów, w których było poza swoją grupą
      najczęstsza inna grupa   dokąd trafia, gdy zmienia grupę
      % w najczęstszej innej   odsetek podziałów w tej grupie
      entropia                 rozproszenie przydziałów w bitach (0 = zawsze ta sama grupa,
                               1 = po równo między dwiema grupami)
    """
    counts = None
    for p in partitions:
        a = align_labels(p, reference)
        ct = pd.crosstab(a.index, a)  # zdjęcie × grupa, 1 tam, gdzie zdjęcie trafiło
        counts = ct if counts is None else counts.add(ct, fill_value=0)
    counts = counts.reindex(reference.index, fill_value=0).fillna(0)
    n = counts.sum(axis=1)
    P = counts.div(n.replace(0, np.nan), axis=0)

    # odsetek we własnej grupie; zdjęcia bez grupy (-1) -> NaN
    own = pd.Series([P.at[i, g] if g in P.columns and g != -1 else np.nan
                     for i, g in reference.items()], index=reference.index)
    # najczęstsza inna grupa: własną grupę maskujemy
    others = P.copy()
    for g in set(reference) & set(P.columns):
        others.loc[reference == g, g] = -1
    other_group = others.idxmax(axis=1)
    other_share = others.max(axis=1).clip(lower=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -(P * np.log2(P.where(P > 0))).sum(axis=1)

    out = pd.DataFrame({
        "grupa": reference,
        "n podziałów": n.astype(int),
        "% w innej grupie": 100 * (1 - own),
        "najczęstsza inna grupa": other_group.where(other_share > 0).astype("Int64"),
        "% w najczęstszej innej": 100 * other_share,
        "entropia": entropy,
    })
    return out.sort_values(["% w innej grupie", "entropia"], ascending=False)


def _n_groups(bs):
    # liczba skupisk metody (bez szumu) w podziale na pełnych danych
    return len(set(bs.reference.labels) - {-1})


def image_stability(stab, methods, k, ascending=False, n=None, reference=None, align_to=None,
                    min_size=10, target_emotions=None, groups=None):
    """
    Stabilność przydziału każdego zdjęcia w wybranych metodach o tej samej liczbie grup k.

    1. Grupy odniesienia: konsensus z prób subsamplingu wybranych metod (macierz
       współprzypisania cięta na dokładnie k grup; consensus_clustering).
    2. Dla każdej metody: stabilność zdjęcia = % jej prób, w których zdjęcie było w swojej
       grupie konsensusu (100 − "% w innej grupie" z assignment_instability).
    3. Średnia stabilność z porównywanych metod; po niej sortowanie (remisy, np. 100% we
       wszystkich metodach, rozstrzyga membership, czyli średnie współprzypisanie zdjęcia
       z resztą jego grupy).

    stab: wynik cluster_stability.
    methods: nazwy metod jak w stability_specs (klucze stab.details), np.
             ["K-Means k=4", "Ward k=4"]. Wszystkie muszą dawać k grup.
    ascending: False = najstabilniejsze zdjęcia na górze, True = najbardziej niestabilne.
    n: ile zdjęć zwrócić (None = wszystkie).
    reference: np. target_emotion -> dodatkowa kolumna.
    align_to: podział odniesienia -> numery / kolory grup jak w pozostałych wykresach.
    min_size: grupy konsensusu mniejsze od min_size -> -1.
    target_emotions: lista wartości `reference` (np. ["awe", "excitement"]) -> tylko zdjęcia
                     z tymi etykietami (wymaga reference).
    groups: lista numerów grup odniesienia (np. [0, 2]) -> tylko zdjęcia z tych grup.
    Filtry działają po wyznaczeniu grup i stabilności na wszystkich zdjęciach, więc nie
    zmieniają wyników, tylko zawężają tabelę.

    Zwraca obiekt z polami:
      table      wiersz = zdjęcie: grupa, stabilność w każdej metodzie [%], średnia
                 stabilność, membership (i reference); posortowane wg średniej
      consensus  wynik consensus_clustering (grupy odniesienia)
      M          macierz współprzypisania
    """
    if target_emotions is not None:
        if reference is None:
            raise ValueError("target_emotions wymaga podania reference (np. df['target_emotion']).")
        missing = sorted(set(target_emotions) - set(reference.dropna()))
        if missing:
            raise ValueError(f"Brak w reference: {missing}. Dostępne: "
                             f"{sorted(reference.dropna().unique())}")
    methods = list(methods)
    unknown = [m for m in methods if m not in stab.details]
    if unknown:
        raise ValueError(f"Brak w stab.details: {unknown}. Dostępne: {list(stab.details)}")
    wrong_k = {m: _n_groups(stab.details[m]) for m in methods if _n_groups(stab.details[m]) != k}
    if wrong_k:
        raise ValueError(f"Metody o innej liczbie grup niż k = {k}: {wrong_k}")

    partitions = [p for m in methods for p in stab.details[m].partitions]
    index = stab.details[methods[0]].reference.labels.index
    M = coassociation(partitions, index)
    cons = consensus_clustering(M, n_clusters=k, min_size=min_size, align_to=align_to)

    table = pd.DataFrame({"grupa": cons.labels})
    for m in methods:
        inst = assignment_instability(stab.details[m].partitions, cons.labels)
        table[m] = 100 - inst["% w innej grupie"]
    table["średnia stabilność"] = table[methods].mean(axis=1)
    table["membership"] = cons.membership
    if reference is not None:
        table[reference.name or "reference"] = reference.reindex(table.index)

    if target_emotions is not None:
        table = table[reference.reindex(table.index).isin(target_emotions)]
    if groups is not None:
        missing = sorted(set(groups) - set(cons.labels))
        if missing:
            raise ValueError(f"Brak grup {missing}. Grupy odniesienia: "
                             f"{sorted(set(cons.labels))}")
        table = table[table["grupa"].isin(groups)]

    # zdjęcia bez grupy konsensusu (-1) nie mają stabilności -> na koniec
    table = table.sort_values(["średnia stabilność", "membership"], ascending=ascending,
                              na_position="last")
    if n is not None:
        table = table.head(n)
    return SimpleNamespace(table=table, consensus=cons, M=M)


def emotion_stability(stab, methods, k, reference, ascending=True, n=None, align_to=None,
                      target_emotions=None, groups=None, threshold=50, colors=None, plot=True):
    """
    Stabilność emocji docelowych: jak często zdjęcia z daną etykietą (np. target_emotion)
    zmieniają skupisko w porównywanych metodach (image_stability, uśrednione po zdjęciach).

    Dla każdej etykiety: liczba zdjęć, średnia stabilność jej zdjęć w każdej metodzie,
    "średnia stabilność" (średnia z metod; po niej sortowanie), mediana średniej stabilności
    zdjęć i odsetek zdjęć ze średnią stabilnością < threshold %.

    methods, k, align_to: jak w image_stability.
    ascending: True = najbardziej niestabilne emocje na górze, False = najstabilniejsze.
    n: ile emocji zwrócić (None = wszystkie).
    target_emotions: lista etykiet do porównania (None = wszystkie).
    groups: tylko zdjęcia z tych grup odniesienia (np. stabilność emocji w grupie 0).
    colors: {etykieta: kolor} do wykresu; plot=False -> sama tabela.
    Wykres: słupek = średnia stabilność, znaczniki = średnia w każdej metodzie (rozrzut
    znaczników = na ile wynik zależy od metody).

    Zwraca obiekt z polami: table (wiersz = etykieta), images (tabela image_stability).
    """
    res = image_stability(stab, methods, k, reference=reference, align_to=align_to,
                          target_emotions=target_emotions, groups=groups)
    img = res.table.dropna(subset=["średnia stabilność"])
    ref = img[reference.name or "reference"]
    g = img.groupby(ref)
    table = g[list(methods)].mean()
    table.insert(0, "n zdjęć", g.size())
    table["średnia stabilność"] = g["średnia stabilność"].mean()
    table["mediana stabilności zdjęć"] = g["średnia stabilność"].median()
    table[f"% zdjęć < {threshold}%"] = 100 * (img["średnia stabilność"] < threshold).groupby(ref).mean()
    table = table.sort_values("średnia stabilność", ascending=ascending)
    table.index.name = reference.name or "reference"
    if n is not None:
        table = table.head(n)

    if plot:
        fig, ax = plt.subplots(figsize=(8, 0.4 * len(table) + 1.5))
        y = np.arange(len(table))
        ax.barh(y, table["średnia stabilność"], height=0.65,
                color=[(colors or {}).get(e, "#888888") for e in table.index])
        markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
        for i, m in enumerate(methods):
            ax.scatter(table[m], y, marker=markers[i % len(markers)], s=28, color="#222222",
                       zorder=3, label=m)
        ax.set_yticks(y, [f"{e} (n={int(c)})" for e, c in table["n zdjęć"].items()], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("średnia stabilność zdjęć [%] (słupek = średnia z metod)")
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        order = "najmniej" if ascending else "najbardziej"
        ax.set_title(f"Stabilność emocji docelowych (k = {k}; od {order} stabilnych)")
        fig.tight_layout()
        plt.show()
    return SimpleNamespace(table=table, images=res.table)


def plot_assignment_instability(inst, emb, reference=None, colors=None, order=None, top=20,
                                title=None, images=None):
    """
    Mapa zdjęć zmieniających grupę (wynik assignment_instability) w układach z embed_2d.

    Kolor punktu = % podziałów, w których zdjęcie było poza swoją grupą (ciemniej = częściej);
    `top` najczęściej zmieniających grupę zdjęć zaznaczonych czarnym pierścieniem.
    reference (np. target_emotion) -> dodatkowy wykres: średni % zmiany grupy dla każdej
    kategorii (które emocje docelowe dają zdjęcia "pomiędzy" grupami).
    Po najechaniu na punkt: nazwa zdjęcia, etykieta i wiersz z `inst`;
    images=<folder ze zdjęciami> -> także miniatura zdjęcia.
    Zwraca tabelę per kategoria (gdy podano reference).
    """
    v = inst["% w innej grupie"]
    top_idx = v.dropna().sort_values(ascending=False).index[:top]
    names = list(emb)
    n_panels = len(names) + (reference is not None)
    titles = [f"{name}: % podziałów w innej grupie" for name in names] + \
             (["Wg emocji docelowej"] if reference is not None else [])
    fig = make_subplots(1, n_panels, subplot_titles=titles, horizontal_spacing=0.05)

    info = inst.copy()
    if reference is not None:
        info.insert(0, "etykieta", reference.reindex(inst.index))
    cd = pd.DataFrame(_hover_info(info, info.columns), index=inst.index)
    o = v.fillna(0).sort_values().index  # najczęściej zmieniające grupę na wierzchu
    for j, name in enumerate(names, start=1):
        xy = emb[name].loc[inst.index]
        fig.add_trace(go.Scatter(
            x=xy.loc[o].iloc[:, 0], y=xy.loc[o].iloc[:, 1], mode="markers",
            customdata=cd.loc[o].to_numpy(), hovertemplate=HOVER_TEMPLATE, showlegend=False,
            marker=dict(size=6, color=v[o].fillna(0), coloraxis="coloraxis",
                        line=dict(color="#bbbbbb", width=0.3))), row=1, col=j)
        fig.add_trace(go.Scatter(
            x=xy.loc[top_idx].iloc[:, 0], y=xy.loc[top_idx].iloc[:, 1], mode="markers",
            customdata=cd.loc[top_idx].to_numpy(), hovertemplate=HOVER_TEMPLATE,
            showlegend=False,
            marker=dict(size=13, symbol="circle-open", color="#111111", line_width=1.5)),
            row=1, col=j)
        fig.update_xaxes(showticklabels=False, row=1, col=j)
        fig.update_yaxes(showticklabels=False, row=1, col=j)

    summary = None
    if reference is not None:
        ref = reference.reindex(inst.index)
        summary = pd.DataFrame({
            "n": ref.value_counts(),
            "średni % w innej grupie": v.groupby(ref).mean(),
            "zdjęcia > 25%": (v > 25).groupby(ref).sum(),
        })
        levels = [l for l in (order or summary.index) if l in summary.index]
        summary = summary.reindex(levels)
        fig.add_trace(go.Bar(
            x=summary["średni % w innej grupie"], y=levels, orientation="h", showlegend=False,
            marker_color=[colors.get(l, "#888888") if colors else "#888888" for l in levels],
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>"), row=1, col=n_panels)
        fig.update_xaxes(title_text="średni % podziałów w innej grupie", row=1, col=n_panels)
        fig.update_yaxes(autorange="reversed", tickfont_size=10, row=1, col=n_panels)

    fig.update_layout(
        title=title or f"Zdjęcia zmieniające grupę (pierścień: {top} najczęściej)",
        hovermode="closest", width=360 * n_panels + 120, height=480,
        coloraxis=dict(colorscale="Reds", cmin=0, cmax=max(50, v.max()),
                       colorbar=dict(title="% w innej grupie", orientation="h", len=0.5,
                                     x=len(names) / n_panels / 2, y=-0.08, yanchor="top")))
    _show(fig, images)
    return summary


# ---------------------------------------------------------------------------
# Wymiary bipolarne (sekcja "Dodatkowa analiza")
#
# `pairs` we wszystkich funkcjach to słownik {nazwa wymiaru: (biegun +, biegun −)},
# np. {"valence": ("positive_mean", "negative_mean")}. Biegun − = None oznacza
# wymiar jednobiegunowy (tylko jedna skala).
# ---------------------------------------------------------------------------

def check_bipolarity(data, pairs, method="spearman", threshold=-0.5):
    """
    Sprawdza, czy dwie skale z każdej pary są przeciwnymi końcami jednej osi.

    Jeśli tak, zdjęcie oceniane wysoko na biegunie + powinno być nisko oceniane
    na biegunie −, czyli korelacja obu skal (po wszystkich zdjęciach) jest silnie ujemna.
    Para jest uznana za bipolarną, gdy r <= threshold (domyślnie −0.5; próg umowny).

    Zwraca tabelę z wierszem na parę: nazwy biegunów, ich SD, korelacja i werdykt.
    """
    rows = {}
    for name, (pos, neg) in pairs.items():
        # wymiar jednobiegunowy nie ma drugiej skali -> nie ma czego korelować
        if neg is None:
            continue

        # korelacja dwóch kolumn liczona po wszystkich zdjęciach (wierszach);
        # spearman (domyślnie) patrzy na rangi, więc jest odporny na nieliniowość i odstające
        r = data[pos].corr(data[neg], method=method)

        rows[name] = {
            "biegun +": pos,
            "biegun −": neg,
            # SD obu biegunów: przy method="raw" w make_bipolar biegun o większym SD
            # dominuje różnicę, więc warto widzieć, czy rozrzuty są podobne
            "SD +": round(data[pos].std(), 2),
            "SD −": round(data[neg].std(), 2),
            f"r ({method})": round(r, 2),
            "bipolarny?": r <= threshold,
        }

    # pd.DataFrame z {para: {kolumna: wartość}} ustawia pary jako kolumny,
    # więc transpozycja (.T) daje jeden wiersz na parę
    return pd.DataFrame(rows).T


def make_bipolar(data, pairs, method="z"):
    """
    Liczy wymiary bipolarne: jedna kolumna wynikowa na każdą parę skal.

    method: "raw" -> pos − neg
                     wynik w jednostkach skali; > 0 = zdjęcie oceniane bardziej na +
                     niż na −, 0 = obie oceny równe. Biegun o większym SD waży więcej.
            "z"   -> (z(pos) − z(neg)) / 2
                     każdy biegun najpierw standaryzowany (średnia 0, SD 1), więc oba
                     mają tę samą wagę; 0 = zdjęcie przeciętne na tle całego zbioru.
    Biegun − = None -> wymiar jednobiegunowy: sama skala +
                       ("raw" bez zmian, "z" po standaryzacji).

    Zwraca DataFrame z kolumnami = nazwy wymiarów i tym samym indeksem co `data`
    (dzięki temu można potem dołączyć np. target_emotion przez .join).
    """
    # z-score kolumny: (x − średnia) / SD -> średnia 0, SD 1
    # (SD z pandas, czyli próbkowe, ddof=1)
    z = lambda s: (s - s.mean()) / s.std()

    out = {}
    for name, (pos, neg) in pairs.items():
        a = data[pos]

        if method == "raw":
            # zwykła różnica ocen; przy braku bieguna − zostaje sama skala +
            out[name] = a - data[neg] if neg else a

        elif method == "z":
            # z(pos) − z(neg) = z(pos) + (−z(neg)): biegun − jest odwrócony, żeby oba
            # wskazywały ten sam kierunek osi, a dzielenie przez 2 robi z tego średnią
            # dwóch wskaźników -> wynik w skali zbliżonej do pojedynczego z-score
            out[name] = (z(a) - z(data[neg])) / 2 if neg else z(a)

        else:
            raise ValueError(f"Nieznana metoda: {method}")

    return pd.DataFrame(out, index=data.index)


def plot_pole_pairs(data, pairs, hue=None, colors=None, order=None, alpha=0.6, s=15):
    """
    Wykres punktowy biegun + (oś X) vs biegun − (oś Y), osobny panel dla każdej pary.

    Każdy punkt to jedno zdjęcie. Para bipolarna układa się wzdłuż przekątnej ↘
    (wysoko na + = nisko na −). Chmura bez wyraźnego kierunku lub rosnąca ↗ oznacza,
    że skale nie są przeciwieństwami. W tytule panelu: korelacja Spearmana ρ.

    hue: kolumna do kolorowania punktów (np. "target_emotion"),
    colors: {wartość: kolor}, order: kolejność wartości w legendzie.
    """
    # pomijamy wymiary jednobiegunowe (nie mają osi Y)
    pairs = {k: v for k, v in pairs.items() if v[1] is not None}
    n = len(pairs)

    # jeden wiersz paneli, po jednym na parę; squeeze=False -> axes zawsze 2D (axes[0] = wiersz)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), squeeze=False)

    # zip łączy kolejne osie z kolejnymi parami; enumerate daje numer panelu (i)
    for i, (ax, (name, (pos, neg))) in enumerate(zip(axes[0], pairs.items())):
        # legenda tylko na ostatnim panelu - na pozostałych byłaby powtórzona
        sns.scatterplot(data=data, x=pos, y=neg, hue=hue, palette=colors, hue_order=order,
                        alpha=alpha, s=s, ax=ax, legend="auto" if i == n - 1 else False)
        r = data[pos].corr(data[neg], method="spearman")
        ax.set_title(f"{name}: ρ = {r:.2f}")

    if hue is not None:
        # legenda przesunięta poza obszar ostatniego panelu (na prawo), żeby nie zasłaniała punktów
        axes[0, -1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_dims(data, dims, color=None, colors=None, order=None, title=None,
              opacity=0.7, marker_size=None, width=900, height=None):
    """
    Interaktywny wykres punktowy (plotly) w przestrzeni wymiarów - bez PCA.

    dims: 2 albo 3 nazwy kolumn (np. wynik make_bipolar) -> wykres 2D albo 3D.
    Każdy punkt to jedno zdjęcie; po najechaniu widać jego nazwę (indeks `data`).
    Na wykresie 2D linie w 0 dzielą przestrzeń na ćwiartki
    (np. valence > 0 i arousal > 0 = zdjęcia pozytywne i pobudzające).

    color: kolumna do kolorowania, colors: {wartość: kolor},
    order: kolejność w legendzie (domyślnie kolejność kluczy `colors`).
    """
    # plotly potrzebuje indeksu (nazwy zdjęć) jako zwykłej kolumny, żeby pokazać go w hoverze
    df_plot = data.reset_index()

    # parametry wspólne dla 2D i 3D; hover_name = kolumna wyświetlana pogrubioną czcionką w hoverze
    # (reset_index nazywa kolumnę "index", jeśli indeks nie miał nazwy)
    kwargs = dict(color=color, hover_name=data.index.name or "index",
                  opacity=opacity, width=width, title=title)

    if color is not None:
        # kolejność legendy: `order`, a gdy go brak - kolejność kluczy `colors`
        # (list(słownik) zwraca listę kluczy)
        kwargs["category_orders"] = {color: list(order or colors or [])}
    if colors:
        kwargs["color_discrete_map"] = colors

    # przypisanie wymiarów do osi: 2 wymiary -> x, y; 3 wymiary -> x, y, z
    axes = dict(zip(["x", "y", "z"], dims))

    if len(dims) == 3:
        # 3D: mniejsze punkty i wyższy wykres (domyślnie), bo punkty nachodzą na siebie
        fig = px.scatter_3d(df_plot, **axes, height=height or 750, **kwargs)
        fig.update_traces(marker=dict(size=marker_size or 4))
    else:
        fig = px.scatter(df_plot, **axes, height=height or 650, **kwargs)
        fig.update_traces(marker=dict(size=marker_size or 7))
        # linie przerywane w 0 na obu osiach -> podział na ćwiartki
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        fig.add_vline(x=0, line_dash="dot", line_color="gray")

    fig.show()
    return fig
