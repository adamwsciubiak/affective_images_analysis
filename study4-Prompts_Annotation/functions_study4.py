"""Functions used only by study 4 (LLM ratings of image prompts)."""

import json
import re
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def request_body(instructions, prompt, label, definition, model, temperature, reasoning_effort):
    """The body of one request (one image prompt, one scale), the same in the calibration and in the Batch API."""
    user_message = instructions["user"].format(prompt=prompt, label=label, definition=definition)
    return {
        "model": model,
        "reasoning": {"effort": reasoning_effort},
        "temperature": temperature,
        "input": [{"role": "system", "content": instructions["system"]}, {"role": "user", "content": user_message}],
    }


def ask(client, instructions, prompt, label, definition, model, temperature, reasoning_effort):
    """One request: one image prompt, one scale. Returns the raw answer and the tokens used."""
    response = client.responses.create(
        **request_body(instructions, prompt, label, definition, model, temperature, reasoning_effort))
    return response.output_text, response.usage.input_tokens, response.usage.output_tokens


def parse_rating(answer):
    """A rating is a single number from 1 to 7 (whole or with decimals); anything else is missing (NaN)."""
    match = re.fullmatch(r"\s*([1-7](?:\.\d*)?)\s*", str(answer))
    return float(match.group(1)) if match and float(match.group(1)) <= 7 else float("nan")


def run_calibration(version, instructions, calibration, scales, client, model, labels, definitions, out_dir,
                    n_runs=10, temperature=0.5, reasoning_effort="none", max_workers=8):
    """Test one version of the instructions on the calibration prompts and compare GPT with the humans.

    calibration: one row per prompt (index = prompt id) with the columns "prompt", "category" and one column per
    scale (the human means). labels / definitions: scale -> name / definition shown to the model.
    The temperature of the version ("temperature" in instructions) overrides the default.
    Saves every answer (answers_<version>.csv), the instructions (instructions_<version>.json) and the comparison
    (summary_<version>.csv) to out_dir. If answers_<version>.csv exists, no request is sent: it is read instead.
    """
    out_dir = Path(out_dir)
    temperature = instructions.get("temperature", temperature)
    answers_file = out_dir / f"answers_{version}.csv"
    if answers_file.is_file():  # already tested: read the saved answers, do not call the API again
        answers = pd.read_csv(answers_file)
        run_at = pd.Timestamp.fromtimestamp(answers_file.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        print(f"Calibration of version {version} has already been run ({run_at}); no requests were sent.\n"
              f"The results below are read from {answers_file.name} (the last call of the model).\n")
        answers["rating"] = answers["answer"].map(parse_rating)  # re-read from the raw answer with the current rule
    else:
        jobs = [(prompt_id, scale, run) for prompt_id in calibration.index for scale in scales
                for run in range(1, n_runs + 1)]

        def one_job(job):
            prompt_id, scale, _ = job
            return ask(client, instructions, calibration.at[prompt_id, "prompt"], labels[scale], definitions[scale],
                       model, temperature, reasoning_effort)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(one_job, jobs))
        answers = pd.concat([pd.DataFrame(jobs, columns=["prompt_id", "scale", "run"]),
                             pd.DataFrame(results, columns=["answer", "input_tokens", "output_tokens"])], axis=1)
        answers.insert(0, "version", version)
        answers["rating"] = answers["answer"].map(parse_rating)
        answers["model"], answers["reasoning_effort"], answers["temperature"] = model, reasoning_effort, temperature
        out_dir.mkdir(exist_ok=True)
        answers.to_csv(answers_file, index=False)
        (out_dir / f"instructions_{version}.json").write_text(json.dumps(instructions, indent=2, ensure_ascii=False))

    print(f"Version {version}: {answers['rating'].notna().sum()} valid answers of {len(answers)}\n")
    summary = compare_with_humans(answers, calibration, scales, calibration["category"])
    summary.insert(0, "version", version)
    summary.to_csv(out_dir / f"summary_{version}.csv", index=False)
    return summary


def compare_with_humans(answers, human, scales, category):
    """Compare the mean of the GPT runs with the human mean, for each prompt x scale.

    answers: one row per request (prompt_id, scale, rating). human: prompt id -> human mean of each scale.
    category: Series, prompt id -> its label (one label per prompt: the columns of the printed table).
    Returns one row per prompt x scale: GPT mean, SD and number of valid answers, the human mean, the error
    (GPT - humans) and the absolute error. Prints the table, the MAE per category, the worst category MAE and the
    MAE across all values.
    """
    summary = (answers.groupby(["prompt_id", "scale"], sort=False)["rating"]
               .agg(gpt_mean="mean", gpt_sd="std", n_valid="count").reset_index())
    summary.insert(1, "category", summary["prompt_id"].map(category))
    summary["human"] = [human.at[p, s] for p, s in zip(summary["prompt_id"], summary["scale"])]
    summary["error"] = summary["gpt_mean"] - summary["human"]  # GPT - humans: > 0 = GPT overestimates
    summary["abs_error"] = summary["error"].abs()

    categories = list(category[category.index.isin(summary["prompt_id"])].unique())
    category_mae = summary.groupby("category")["abs_error"].mean()[categories]
    print("GPT mean (human mean) per scale and category:")
    cell = summary["gpt_mean"].round(2).astype(str) + " (" + summary["human"].round(2).astype(str) + ")"
    print(summary.assign(cell=cell).pivot(index="scale", columns="category", values="cell")
          .loc[list(scales), categories].to_string(), "\n")
    print("MAE per category:", category_mae.round(2).to_dict())
    print(f"Worst category MAE (criterion): {category_mae.max():.3f}; "
          f"MAE across all {len(summary)} values: {summary['abs_error'].mean():.3f}")
    return summary


def answer_spread(answers, group_cols=("prompt_id", "scale"), value_col="rating"):
    """Spread of the repeated LLM answers to the same request.

    One row per group (e.g. prompt x scale): number of valid answers, mean, SD, min, max, range (max - min),
    number of different answers, the most frequent answer and how many answers repeat it.
    """
    grouped = answers.groupby(list(group_cols), sort=False)[value_col]
    spread = grouped.agg(n_valid="count", mean="mean", sd="std", min="min", max="max", n_different="nunique")
    spread.insert(spread.columns.get_loc("n_different"), "range", spread["max"] - spread["min"])
    spread["most_frequent"] = grouped.agg(lambda x: x.mode().iloc[0] if x.notna().any() else float("nan"))
    spread["n_most_frequent"] = grouped.agg(lambda x: int(x.value_counts().iloc[0]) if x.notna().any() else 0)
    return spread.reset_index()


def batch_requests(prompts, scales, instructions, labels, definitions, model, n_runs, temperature, reasoning_effort):
    """The lines of a Batch API input file: one request per prompt x scale x run (Responses endpoint).

    prompts: Series, prompt id -> prompt text. custom_id = "<prompt id>_<scale>_<run>", e.g. "P001_Positive_01".
    """
    requests = []
    for prompt_id, prompt in prompts.items():
        for scale in scales:
            body = request_body(instructions, prompt, labels[scale], definitions[scale], model, temperature,
                                reasoning_effort)
            requests += [{"custom_id": f"{prompt_id}_{scale}_{run:02d}", "method": "POST", "url": "/v1/responses",
                          "body": body} for run in range(1, n_runs + 1)]
    return requests


def submit_batch(client, requests, name, out_dir):
    """Upload the requests and start a batch; its ids are saved to batch_<name>.json in out_dir.

    If batch_<name>.json exists, the batch has already been sent: nothing is sent again.
    """
    out_dir = Path(out_dir)
    info_file = out_dir / f"batch_{name}.json"
    if info_file.is_file():
        info = json.loads(info_file.read_text())
        print(f"Batch '{name}' has already been sent ({info['sent_at']}, {info['n_requests']} requests, "
              f"id {info['batch_id']}); nothing was sent again.")
        return info["batch_id"]
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in requests).encode("utf-8")
    input_file = client.files.create(file=(f"requests_{name}.jsonl", content), purpose="batch")
    batch = client.batches.create(input_file_id=input_file.id, endpoint="/v1/responses", completion_window="24h",
                                  metadata={"name": name})
    info = {"name": name, "batch_id": batch.id, "input_file_id": input_file.id, "n_requests": len(requests),
            "sent_at": datetime.now().strftime("%Y-%m-%d %H:%M")}
    out_dir.mkdir(exist_ok=True)
    info_file.write_text(json.dumps(info, indent=2))
    print(f"Batch '{name}' sent: {len(requests)} requests, id {batch.id}, status {batch.status}. "
          f"Results within 24 hours.")
    return batch.id


def _batch_answer(line):
    """One line of a batch output (or error) file -> one row: the answer and what is needed to check it."""
    response = line.get("response") or {}
    body = response.get("body") or {}
    text = "".join(content.get("text", "") for item in body.get("output") or [] if item.get("type") == "message"
                   for content in item.get("content") or [] if content.get("type") == "output_text")
    usage = body.get("usage") or {}
    error = line.get("error") or body.get("error")
    return {"custom_id": line["custom_id"], "answer": text if body.get("output") else None,
            "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
            "model_snapshot": body.get("model"), "status_code": response.get("status_code"),
            "response_status": body.get("status"), "error": json.dumps(error) if error else None}


def collect_batch(client, name, out_dir, wait_minutes=0, check_every=60, **settings):
    """Check a batch sent by submit_batch; when it is completed, save every answer to answers_<name>.csv.

    One row per request: prompt_id, scale, run, the raw answer, the rating (parse_rating), the tokens, the model
    snapshot that answered (response.model), the status and the error, if any. settings (e.g. version, model,
    temperature) are added as columns. wait_minutes > 0: the status is checked every check_every seconds until
    the batch ends or wait_minutes pass. Returns None while the batch is not completed. If answers_<name>.csv
    exists, it is read and the API is not called.
    """
    out_dir = Path(out_dir)
    answers_file = out_dir / f"answers_{name}.csv"
    if answers_file.is_file():
        answers = pd.read_csv(answers_file)
        answers["rating"] = answers["answer"].map(parse_rating)  # re-read from the raw answer with the current rule
        print(f"Results of batch '{name}' have already been downloaded; read from {answers_file.name}.\n")
    else:
        info = json.loads((out_dir / f"batch_{name}.json").read_text())
        deadline = time.monotonic() + wait_minutes * 60
        while True:
            batch = client.batches.retrieve(info["batch_id"])
            counts = batch.request_counts
            print(f"{datetime.now():%H:%M} batch '{name}' (sent {info['sent_at']}): status {batch.status}; "
                  f"{counts.completed} completed, {counts.failed} failed of {counts.total} requests.", flush=True)
            if batch.status in ("completed", "failed", "expired", "cancelled") or time.monotonic() >= deadline:
                break
            time.sleep(check_every)
        if batch.status in ("failed", "expired", "cancelled"):  # keep the record, so that the batch can be sent again
            errors = [e.message for e in (batch.errors.data if batch.errors else [])]
            failed_file = out_dir / f"batch_{name}_failed_{datetime.now():%Y%m%d-%H%M}.json"
            failed_file.write_text(json.dumps(info | {"status": batch.status, "errors": errors}, indent=2))
            (out_dir / f"batch_{name}.json").unlink()
            print(f"The batch ended without results (status {batch.status}; {'; '.join(errors) or 'no message'}).\n"
                  f"Its record was moved to {failed_file.name}, so it can be sent again.")
            return None
        if batch.status != "completed":
            print("The results are not ready: run this cell again later.")
            return None
        lines = []
        for file_id in (batch.output_file_id, batch.error_file_id):
            if file_id:
                lines += client.files.content(file_id).text.splitlines()
        answers = pd.DataFrame([_batch_answer(json.loads(line)) for line in lines if line.strip()])
        ids = answers.pop("custom_id").str.split("_", expand=True)
        answers.insert(0, "prompt_id", ids[0])
        answers.insert(1, "scale", ids[1])
        answers.insert(2, "run", ids[2].astype(int))
        answers.insert(4, "rating", answers["answer"].map(parse_rating))
        for column, value in settings.items():
            answers[column] = value
        answers = answers.sort_values(["prompt_id", "scale", "run"]).reset_index(drop=True)
        answers.to_csv(answers_file, index=False)
        print(f"Saved to {answers_file.name}.\n")

    print(f"{answers['rating'].notna().sum()} valid ratings of {len(answers)} requests; "
          f"{answers['error'].notna().sum()} requests with an error.")
    print("Model snapshots that answered:", answers["model_snapshot"].value_counts().to_dict())
    print(f"Tokens: {answers['input_tokens'].sum():,.0f} input, {answers['output_tokens'].sum():,.0f} output "
          f"(mean per request: {answers['input_tokens'].mean():.0f} / {answers['output_tokens'].mean():.1f}).")
    return answers


def run_batch_in_parts(client, prompts, name, out_dir, prompts_per_part, request_settings, wait_minutes=60,
                       **settings):
    """Annotate the prompts in parts sent one after another (one batch per part), to stay under the queue limit.

    Each run of this function continues where the last one stopped: it waits for the part in progress (up to
    wait_minutes), downloads it (answers_<name>_<part>.csv), sends the next part with the next prompts_per_part
    prompts not yet answered, and so on, until all prompts are answered; then all parts are combined and saved to
    answers_<name>.csv and returned. Returns None when it stops earlier (a part not finished in time, or a part
    that failed: run again; after a failure because of the limit, lower prompts_per_part first: the parts already
    answered are kept). request_settings: the arguments of batch_requests besides the prompts; settings: columns
    added to every answer (see collect_batch).
    """
    out_dir = Path(out_dir)
    part_pattern = re.compile(rf"batch_{name}_(\d+)(_failed_.*)?\.json")
    while True:
        answer_files = sorted(out_dir.glob(f"answers_{name}_*.csv"))
        answered = pd.concat([pd.read_csv(f, usecols=["prompt_id"]) for f in answer_files])["prompt_id"].unique() \
            if answer_files else []
        in_progress = [f for f in out_dir.glob(f"batch_{name}_*.json")
                       if part_pattern.fullmatch(f.name) and not part_pattern.fullmatch(f.name).group(2)
                       and not (out_dir / f"answers_{f.stem[len('batch_'):]}.csv").is_file()]
        if in_progress:  # a part was sent: wait for it and download it
            part = in_progress[0].stem[len("batch_"):]
            if collect_batch(client, part, out_dir, wait_minutes=wait_minutes, **settings) is None:
                print(f"\nStopped at part {part}: run this cell again later "
                      "(after a failure because of the limit, lower the number of prompts per part first).")
                return None
            print()
            continue
        remaining = prompts[~prompts.index.isin(answered)]
        if remaining.empty:  # all parts done
            answers = pd.concat([pd.read_csv(f) for f in answer_files], ignore_index=True)
            answers["rating"] = answers["answer"].map(parse_rating)
            answers = answers.sort_values(["prompt_id", "scale", "run"]).reset_index(drop=True)
            answers.to_csv(out_dir / f"answers_{name}.csv", index=False)
            print(f"All {answers['prompt_id'].nunique()} prompts answered in {len(answer_files)} parts: "
                  f"{len(answers)} answers, {answers['rating'].notna().sum()} valid; saved to answers_{name}.csv.")
            return answers
        numbers = [int(m.group(1)) for f in out_dir.glob(f"batch_{name}_*.json") if (m := part_pattern.fullmatch(f.name))]
        part = f"{name}_{max(numbers, default=0) + 1:02d}"
        part_prompts = remaining.iloc[:prompts_per_part]
        print(f"{len(answered)} prompts answered, {len(remaining)} remaining; part {part}: {len(part_prompts)} prompts.")
        submit_batch(client, batch_requests(part_prompts, **request_settings), part, out_dir)


def ask_request(client, body):
    """Send one request (a body from request_body) to the standard Responses API; never raises.

    Returns the answer, the tokens, the model snapshot that answered (response.model) and its status; if the
    request fails (after the client's own retries), the error instead, so that it can be sent again later.
    """
    try:
        response = client.responses.create(**body)
        return {"answer": response.output_text, "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens, "model_snapshot": response.model,
                "response_status": response.status, "error": None}
    except Exception as error:  # noqa: BLE001 (any failure of one request must not stop the others)
        return {"answer": None, "input_tokens": None, "output_tokens": None, "model_snapshot": None,
                "response_status": None, "error": f"{type(error).__name__}: {error}"}


def run_standard(client, prompts, name, out_dir, request_settings, max_workers=16, save_every=1000, **settings):
    """Annotate the prompts through the standard API, many requests at a time, saving the progress as it goes.

    The requests are those of batch_requests (prompt x scale x run). Answers already saved in
    answers_<name>_*.csv (parts of earlier runs, also parts downloaded from the Batch API) are not requested
    again, so an interrupted run continues where it stopped. Every save_every requests the successful answers are
    saved to answers_<name>_standard_<n>.csv; failed requests are counted and sent again at the next run. When
    every request has an answer, all parts are combined, saved to answers_<name>.csv and returned (column "api":
    standard or batch); otherwise None. settings: columns added to every answer (see collect_batch).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    requests = batch_requests(prompts, **request_settings)

    def saved_parts():
        files = sorted(out_dir.glob(f"answers_{name}_*.csv"))
        return pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()

    saved = saved_parts()
    done = set() if saved.empty else set(saved["prompt_id"] + "_" + saved["scale"] + "_"
                                         + saved["run"].map("{:02d}".format))
    remaining = [r for r in requests if r["custom_id"] not in done]
    print(f"{len(requests)} requests: {len(done)} already answered, {len(remaining)} to send "
          f"({max_workers} at a time, saved every {save_every}).", flush=True)

    n_failed = 0
    first_part = len(list(out_dir.glob(f"answers_{name}_standard_*.csv"))) + 1
    for i, start in enumerate(range(0, len(remaining), save_every)):
        chunk = remaining[start:start + save_every]
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = pd.DataFrame(list(pool.map(lambda r: ask_request(client, r["body"]), chunk)))
        ids = pd.Series([r["custom_id"] for r in chunk]).str.split("_", expand=True)
        results.insert(0, "prompt_id", ids[0])
        results.insert(1, "scale", ids[1])
        results.insert(2, "run", ids[2].astype(int))
        results.insert(4, "rating", results["answer"].map(parse_rating))
        for column, value in settings.items():
            results[column] = value
        results["api"] = "standard"
        failed = results["error"].notna()
        n_failed += failed.sum()
        results[~failed].to_csv(out_dir / f"answers_{name}_standard_{first_part + i:03d}.csv", index=False)
        print(f"{datetime.now():%H:%M} sent {start + len(chunk)} of {len(remaining)}; "
              f"{failed.sum()} failed in this part" + (f" (e.g. {results.loc[failed, 'error'].iloc[0]})"
                                                      if failed.any() else ""), flush=True)

    if n_failed:
        print(f"\n{n_failed} requests failed: run this cell again to send them again.")
        return None
    answers = saved_parts()
    answers["api"] = answers["api"].fillna("batch") if "api" in answers else "batch"
    answers["rating"] = answers["answer"].map(parse_rating)  # re-read from the raw answer with the current rule
    answers = answers.sort_values(["prompt_id", "scale", "run"]).reset_index(drop=True)
    answers.to_csv(out_dir / f"answers_{name}.csv", index=False)
    print(f"\nAll {len(answers)} requests answered ({answers['prompt_id'].nunique()} prompts; "
          f"{answers['rating'].notna().sum()} valid ratings); saved to answers_{name}.csv.")
    print("API used:", answers["api"].value_counts().to_dict())
    print("Model snapshots that answered:", answers["model_snapshot"].value_counts().to_dict())
    print(f"Tokens: {answers['input_tokens'].sum():,.0f} input, {answers['output_tokens'].sum():,.0f} output.")
    return answers


def concordance(x, y):
    """Lin's concordance correlation coefficient (CCC) of x and y, with its two parts (Lin, 1989).

    Returns (ccc, pearson, bias_correction), where ccc = pearson x bias_correction. The bias-correction factor
    (0-1) is 1 only if x and y have the same mean and the same SD; it shows how much the shift and the stretch of
    the scale lower the CCC. Variances with 1/n, as in Lin (1989).
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    covariance = np.mean((x - x.mean()) * (y - y.mean()))
    ccc = 2 * covariance / (x.var() + y.var() + (x.mean() - y.mean()) ** 2)
    pearson = np.corrcoef(x, y)[0, 1]
    return ccc, pearson, ccc / pearson


def agreement_table(gpt, human, scales, baselines=None):
    """Agreement between the GPT and the human means, one row per scale.

    gpt, human: prompt id -> mean of each scale (the same prompts). baselines: {name: data frame like gpt} with
    predictions made without GPT; the MAE of each is shown next to the MAE of GPT.
    Columns: number of prompts, Spearman, Pearson, CCC and its bias-correction factor, MAE, mean bias
    (GPT - humans), SD of the human and of the GPT means, MAE of each baseline.
    """
    rows = {}
    for scale in scales:
        g, h = gpt[scale], human.loc[gpt.index, scale]
        ccc, pearson, bias_correction = concordance(g, h)
        rows[scale] = {"n": len(g), "spearman": g.corr(h, method="spearman"), "pearson": pearson, "ccc": ccc,
                       "bias_correction": bias_correction, "mae": (g - h).abs().mean(), "bias": (g - h).mean(),
                       "sd_human": h.std(), "sd_gpt": g.std()}
        for name, baseline in (baselines or {}).items():
            rows[scale][f"mae_{name}"] = (baseline.loc[gpt.index, scale] - h).abs().mean()
    return pd.DataFrame(rows).T.rename_axis("scale")


def show_images(rows, image_dir, ncols=5, size=2.6):
    """Show one image per row of `rows` in a grid.

    rows: data frame with the columns "image" (file name in image_dir) and "title" (text above the image),
    and optionally "row_label" (label of the grid row, shown on the left of its first image).
    """
    nrows = -(-len(rows) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * (size + 0.5)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, row) in zip(axes.flat, rows.iterrows()):
        with Image.open(Path(image_dir) / row["image"]) as image:
            image.thumbnail((400, 400))
            ax.imshow(image)
        ax.set_title(row["title"], fontsize=7)
    if "row_label" in rows:
        for i, label in enumerate(rows["row_label"].iloc[::ncols]):
            axes[i, 0].text(-0.08, 0.5, label, transform=axes[i, 0].transAxes, rotation=90, ha="right",
                            va="center", fontsize=10, fontweight="bold")
    fig.tight_layout()
    plt.show()


def plot_gpt_vs_human_interactive(gpt, human, scales, groups, colors, images, texts, image_server, titles=None,
                                  ncols=3):
    """Interactive scatter plots of the GPT vs the human means (plotly), one panel per scale; the tooltip shows
    the image of the point.

    gpt, human: prompt id -> mean of each scale (the same prompts). groups: prompt id -> label, colored by
    `colors` ({label: color}). images: prompt id -> file name of the image shown in the tooltip (served by
    `start_image_server` of functions.py). texts: prompt id -> plain text added to the tooltip (e.g. the prompt).
    titles: {scale: panel title}. The dashed line is the identity line (perfect agreement); axes 1-7.
    """
    import html

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    from functions import show_with_image_tooltip

    titles = titles or {}
    nrows = -(-len(scales) // ncols)
    fig = make_subplots(rows=nrows, cols=ncols, subplot_titles=[titles.get(s, s) for s in scales],
                        horizontal_spacing=0.07, vertical_spacing=0.1)
    for k, scale in enumerate(scales):
        row, col = k // ncols + 1, k % ncols + 1
        for label, color in colors.items():
            ids = groups.index[groups == label].intersection(gpt.index)
            if ids.empty:
                continue
            tips = [f"<b>{html.escape(p)} ({html.escape(str(label))})</b><br>{scale}: GPT {gpt.at[p, scale]:.2f}, "
                    f"humans {human.at[p, scale]:.2f} ({gpt.at[p, scale] - human.at[p, scale]:+.2f})"
                    f"<div style='height:5px'></div>{html.escape(texts[p])}" for p in ids]
            fig.add_trace(go.Scatter(
                x=human.loc[ids, scale], y=gpt.loc[ids, scale], mode="markers", name=str(label), legendgroup=str(label),
                showlegend=(k == 0), marker=dict(size=6, color=color, opacity=0.8, line=dict(width=0.5, color="white")),
                customdata=np.column_stack([images.loc[ids].astype(str), tips])), row=row, col=col)
        fig.add_shape(type="line", x0=1, y0=1, x1=7, y1=7, line=dict(color="black", width=1, dash="dash"),
                      row=row, col=col)
        fig.update_xaxes(range=[1, 7], title_text="human mean (image)", row=row, col=col)
        fig.update_yaxes(range=[1, 7], title_text="GPT mean (prompt)", row=row, col=col)
    fig.update_layout(height=400 * nrows, width=370 * ncols + 170, template="simple_white",
                      legend=dict(title="Target emotion", itemsizing="constant"), margin=dict(t=50, b=40))
    show_with_image_tooltip(fig, image_server)
