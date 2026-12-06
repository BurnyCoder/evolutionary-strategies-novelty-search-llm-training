"""Generated README overview: highlights, side-by-side comparisons, fixed examples, run matrix and summary figures.

Local context: every number here is formatted from `reports/summaries/*.json`, the frozen configs, the
pinned datasets or a run's per-generation `metrics.json`; nothing is typed by hand.
Global context: `novelty-es report-all` calls `write_overview` after both studies are reported, so the
README blocks, the X/Twitter card, the poster and the training animations share one source of truth.

Animation: https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.FuncAnimation.html
GIF writer: https://matplotlib.org/stable/api/_as_gen/matplotlib.animation.PillowWriter.html
Images inside figures: https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.imread.html
GFM tables (escaping `|`): https://github.github.com/gfm/#tables-extension-
"""

from __future__ import annotations

import ast
import json
import textwrap
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Headless backend: report generation never opens a window.
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.ticker import MaxNLocator, PercentFormatter

from .dashboard import read_json
from .data import _evaluate, load_data
from .reporting import REPOSITORY, _percent, markdown_table, replace_generated_block, replay_evidence, report_date

# README marker labels owned by this module; the per-study RESULTS blocks stay in reporting.refresh_readme.
BLOCKS = ("HIGHLIGHTS", "EXAMPLES", "RUN MATRIX")
# Extra copies of the last animation frame; Pillow merges them into one longer final frame.
HOLD_FRAMES = 12
STUDIES = ("pilot", "continuation-seed0-gen100")
ORDER = ("original", "reward_only", "main")  # Baseline, matched control, then the main method.
NAMES = {"original": "Original (baseline)", "reward_only": "Reward-only ES (control)", "main": "Novelty ES (main)"}
SHORT = {"original": "original", "reward_only": "control", "main": "main"}
# The same colours as reporting.plot_results, so every figure encodes a condition identically.
COLORS = {"original": "#607d9b", "reward_only": "#bc681e", "main": "#157f67"}
ES_KEYS = ("population", "sigma", "alpha", "novelty_weight", "memory_size", "rotating_count", "probe_count", "max_new_tokens")


def _split(summary: dict) -> str:
    """The registered primary split: `test` for the pilot, `fresh` for the continuation."""
    return summary.get("primary_split", "test")


def _generation(summary: dict) -> int:
    """Final generation of both arms, read from the recorded coefficient trajectory."""
    return summary["arm_divergence"]["generations"]


def _pp(result: dict | None) -> str:
    """A paired difference and its 95% interval in percentage points."""
    if not result:
        return "missing"
    return f"{100 * result['difference']:+.2f} pp [{100 * result['low']:+.2f}, {100 * result['high']:+.2f}]"


def _verdict(result: dict | None) -> str:
    """Call a paired difference higher or lower only when its interval excludes zero."""
    if not result:
        return "missing"
    word = "higher" if result["low"] > 0 else "lower" if result["high"] < 0 else "no detectable difference"
    return f"{_pp(result)}: {word}"


def _accuracy(summary: dict, name: str) -> str:
    """Greedy accuracy of one condition on the study's primary split."""
    return _percent(summary["methods"][name][_split(summary)]["accuracy"])


def _forms(summary: dict, name: str) -> dict:
    """Post-hoc answer-form counts (subtraction-only templates, token caps) on the primary split."""
    return summary["methods"][name]["templates"][_split(summary)]


def _dose(summary: dict) -> dict:
    """How large the novelty term was relative to each applied main-arm coefficient vector."""
    return summary["methods"]["main"]["training_observations"]["treatment_strength"]


def highlights(pilot: dict, continuation: dict, config: dict) -> str:
    """Labelled positive and negative findings followed by one better/worse table per study."""
    c, p = continuation, pilot
    cs, n = _split(c), c["methods"]["main"][_split(c)]["n"]
    original, control, main = (c["methods"][name][cs] for name in ORDER)
    fm, fr = _forms(c, "main"), _forms(c, "reward_only")
    pm, pr = _forms(p, "main"), _forms(p, "reward_only")
    dose = _dose(c)
    bullets = [
        f"**Negative: the registered hypothesis was not supported.** On {n} fresh problems at generation {_generation(c)}, "
        f"novelty ES (main) scored {_accuracy(c, 'main')} and reward-only ES {_accuracy(c, 'reward_only')}; "
        f"main − control {_pp(c['primary'])}. The generation-{_generation(p)} pilot gave {_accuracy(p, 'main')} and "
        f"{_accuracy(p, 'reward_only')} ({_pp(p['primary'])}). Both studies follow one seed pair, since the continuation extends the pilot's arms, "
        "and the intervals resample problems, not training seeds.",
        f"**Positive, with a caveat: both ES arms beat the original model.** Fresh greedy accuracy rose from "
        f"{_accuracy(c, 'original')} to {_accuracy(c, 'main')} (main) and {_accuracy(c, 'reward_only')} (control); main − original "
        f"{_pp(c['baseline_comparisons'].get('main'))}. Part of the gain is format and brevity: the original model hit the "
        f"{config['max_new_tokens']}-token cap on {original['truncated']} of {original['n']} fresh responses, the trained arms "
        f"on {main['truncated']} (main) and {control['truncated']} (control).",
        f"**Negative: training converged on one answer pattern.** At generation {_generation(c)}, "
        f"{fm['correct_subtraction_only']} of {fm['correct']} correct main answers and {fr['correct_subtraction_only']} of "
        f"{fr['correct']} correct control answers use only subtraction. At generation {_generation(p)} the counts were "
        f"{pm['correct_subtraction_only']} of {pm['correct']} and {pr['correct_subtraction_only']} of {pr['correct']}. "
        f"On fresh problems without a subtraction-only solution, accuracy is {_percent(fm['accuracy_not_subtraction_solvable'])} "
        f"(main) and {_percent(fr['accuracy_not_subtraction_solvable'])} (control).",
        f"**Negative: harder five-number problems stay near zero.** Hard greedy accuracy at generation {_generation(c)} is "
        + ", ".join(f"{_percent(c['methods'][name]['hard'].get('accuracy'))} ({SHORT[name]})"
                    for name in ORDER) + ".",
        f"**Negative: the novelty term barely entered the update.** It supplied on average {100 * dose['mean_share']:.2f}% "
        f"(maximum {100 * dose['max_share']:.2f}%) of the norm of each applied main-arm coefficient vector in the continuation, "
        f"and {100 * _dose(p)['mean_share']:.2f}% in the pilot. With one seed pair, the endpoint contrast cannot separate a "
        "novelty effect from run-to-run divergence.",
    ]
    evidence = replay_evidence()
    ends = [x for x in evidence.get("comparisons", []) if x.get("role") == "endpoint"]
    middles = [x for x in evidence.get("comparisons", []) if x.get("role") == "intermediate"]
    controls = evidence.get("negative_controls", [])
    if ends:
        bullets.append(
            f"**Positive: the training record replays bit for bit.** Re-applying every recorded update to the pinned base "
            f"weights reproduced {sum(x['identical'] for x in ends)} of {len(ends)} saved final FP32 masters and "
            f"{sum(x['identical'] for x in middles)} of {len(middles)} intermediate checkpoints; "
            f"{sum(not x['identical'] for x in controls)} of {len(controls)} negative controls failed to match, as they should."
        )
    text = "\n" + "\n".join(f"- {bullet}" for bullet in bullets) + "\n"
    for summary, title in ((c, f"Generation-{_generation(c)} continuation"), (p, f"Generation-{_generation(p)} pilot")):
        text += (f"\n**{title}, {_split(summary)} set: where novelty ES is better or worse than the baseline and the control**\n\n"
                 + markdown_table(comparison_table(summary)) + "\n")
    text += (
        "\nPaired entries are problem-bootstrap 95% intervals conditional on one training seed. Entries marked "
        "\"no interval\" are descriptive. In the continuation, the original model's hard, probe and sampled results are "
        "reused from the pilot. "
        "No ablation, random-control or seed-sensitivity run has been executed; see the run matrix.\n"
    )
    return text


def comparison_table(summary: dict) -> list[list[str]]:
    """Metric rows by condition columns, with main-minus-control and main-minus-original contrasts."""
    split, methods = _split(summary), summary["methods"]

    def rates(label: str, read) -> list[str]:
        values = [read(methods[name]) for name in ORDER]

        def diff(a, b) -> str:
            return "missing" if a is None or b is None else f"{100 * (a - b):+.2f} pp, no interval"

        return [label, *map(_percent, values), diff(values[2], values[1]), diff(values[2], values[0])]

    def counts(label: str, read) -> list[str]:
        return [label, *(f"{a} of {b}" for a, b in (read(methods[name]) for name in ORDER)), "—", "—"]

    return [
        ["Metric", *(NAMES[name] for name in ORDER), "Main − control", "Main − original"],
        [f"{split.title()} greedy accuracy (primary, {methods['main'][split]['n']} problems)",
         *(_percent(methods[name][split]["accuracy"]) for name in ORDER),
         _verdict(summary["primary"]), _verdict(summary["baseline_comparisons"].get("main"))],
        rates("Hard (five-number) greedy accuracy", lambda m: m["hard"].get("accuracy")),
        rates("Original-test pass@1, sampled", lambda m: m["sampled"].get("pass1")),
        rates("Original-test pass@8, sampled", lambda m: m["sampled"].get("pass8")),
        rates(f"Legal expressions, {split}", lambda m: m[split].get("validity")),
        counts(f"Responses hitting the token cap, {split}", lambda m: (m[split]["truncated"], m[split]["n"])),
        counts("Correct answers that use only subtraction",
               lambda m: (m["templates"][split]["correct_subtraction_only"], m["templates"][split]["correct"])),
        rates("Training-probe accuracy (training data, not held out)", lambda m: m["probes"].get("accuracy")),
    ]


def load_witnesses(data_dir: Path = Path("data")) -> dict[str, str]:
    """Map problem ids to the private reference solution, after the registered hash checks."""
    splits = {**load_data(data_dir), **load_data(data_dir / "continuation")}
    return {row["id"]: row["witness"] for rows in splits.values() for row in rows}


def expression_value(expression: str) -> Fraction:
    """Exact rational value of an already-graded legal expression, using the verifier's own evaluator."""
    return _evaluate(ast.parse(expression, mode="eval").body)[0]


def _code(text: str, limit: int | None = None) -> str:
    """Render text as one inline code span that cannot break a table row."""
    flat = " ".join(text.replace("`", "").split())
    if limit is not None and len(flat) > limit:
        flat = flat[:limit] + "…"
    return "`" + flat.replace("|", "\\|") + "`"


def answer_cell(row: dict, max_new_tokens: int) -> str:
    """Show a response's expression and exact value, or why no legal expression was found."""
    if row["valid"] and row["expression"]:
        verdict = "✓ correct" if row["correct"] else "✗ wrong"
        return f"{_code(row['expression'])} = {expression_value(row['expression'])} {verdict}"
    reason = f"no legal answer; hit the {max_new_tokens}-token cap" if row["truncated"] else "no legal answer"
    return f"✗ {reason}: {_code(row['response'], 40)}"


def example_table(summary: dict, witnesses: dict[str, str], count: int, *, max_new_tokens: int) -> list[list[str]]:
    """The first `count` primary-split problems in fixed order, identical across conditions."""
    examples = {name: summary["examples"][name][:count] for name in ORDER}
    table = [["#", "Numbers → target", "Reference solution", *(NAMES[name] for name in ORDER)]]
    for index, rows in enumerate(zip(*(examples[name] for name in ORDER), strict=True)):
        if len({row["problem_id"] for row in rows}) != 1:
            raise ValueError("Example rows are not aligned by problem id")
        first = rows[0]
        table.append([str(index + 1), f"{first['numbers']} → {first['target']}", _code(witnesses[first["problem_id"]]),
                      *(answer_cell(row, max_new_tokens) for row in rows)])
    return table


def examples_block(pilot: dict, continuation: dict, witnesses: dict[str, str], config: dict, count: int = 8) -> str:
    """Continuation examples in full view; pilot examples inside a collapsible section."""
    cap = config["max_new_tokens"]

    def correct(summary: dict, name: str) -> int:
        return sum(row["correct"] for row in summary["examples"][name][:count])

    def tally(summary: dict) -> str:
        return ", ".join(f"{NAMES[name]} {correct(summary, name)} of {count}" for name in ORDER)

    return (
        f"\nThe first {count} problems of each evaluation set, in their fixed file order, not chosen by outcome. "
        "The reference solution is the generator's private witness; any expression that uses each number once and reaches "
        "the target counts as correct. Values are computed exactly by the project's verifier. "
        "Every condition receives the same prompt; the first one reads:\n\n"
        f"```text\n{continuation['examples']['main'][0]['prompt']}\n```\n\n"
        f"**Generation-{_generation(continuation)} continuation, {_split(continuation)} set.** Correct here: {tally(continuation)}.\n\n"
        + markdown_table(example_table(continuation, witnesses, count, max_new_tokens=cap))
        + f"\n\n<details>\n<summary>Generation-{_generation(pilot)} pilot, {_split(pilot)} set. Correct here: {tally(pilot)}.</summary>\n\n"
        + markdown_table(example_table(pilot, witnesses, count, max_new_tokens=cap))
        + "\n\n</details>\n"
    )


def run_matrix(pilot: dict, continuation: dict, config: dict) -> list[list[str]]:
    """Completed runs from the summaries and frozen ES settings, followed by registered-later plans."""
    seed, model = pilot["seed"], f"{pilot['model_id']} @ `{config.get('model_revision', '')[:7]}`"
    settings = (f"N={config['population']}, σ={config['sigma']}, α={config['alpha']}, "
                f"{config['rotating_count']} rotating + {config['probe_count']} probe prompts")
    novelty = f"{settings}, γ={config['novelty_weight']}, memory {config['memory_size']} per probe"
    spec = continuation["continuation"]
    steps = f"{spec['parent_generation']} → {spec['target_generation']}"

    def status(summary: dict, name: str) -> str:
        return "complete" if summary["methods"][name]["complete"] else "incomplete"

    def evaluation(summary: dict) -> str:
        return f"{_split(summary)}, {summary['methods']['main'][_split(summary)]['n']} problems"

    recovered = " via the registered recovery after an OS interruption" if continuation.get("recovery") else ""
    planned = "not started; needs a new registration"
    return [
        ["Run", "Study", "Starting weights", "Update weight per candidate", "Generations", "ES settings",
         "Primary evaluation", "Status"],
        [NAMES["original"], "both", f"{model}, pretrained", "no task updates", "0", "—",
         f"{evaluation(pilot)}; {evaluation(continuation)}", status(continuation, "original")],
        [f"{NAMES['main']}, seed {seed}", "pilot", "original weights", "z-scored task reward + γ × correct-only novelty",
         f"0 → {_generation(pilot)}", novelty, evaluation(pilot), status(pilot, "main")],
        [f"{NAMES['reward_only']}, seed {seed}", "pilot", "original weights", "z-scored task reward",
         f"0 → {_generation(pilot)}", settings, evaluation(pilot), status(pilot, "reward_only")],
        [f"{NAMES['main']}, seed {seed}", "continuation", f"pilot main at generation {spec['parent_generation']}",
         "z-scored task reward + γ × correct-only novelty", steps, novelty, evaluation(continuation),
         status(continuation, "main")],
        [f"{NAMES['reward_only']}, seed {seed}", "continuation", f"pilot control at generation {spec['parent_generation']}",
         "z-scored task reward", steps, settings, evaluation(continuation), status(continuation, "reward_only") + recovered],
        *([name, "planned", "—", rule, "—", "—", "to be registered", planned] for name, rule in (
            ("Placebo novelty", "z-scored task reward + γ × shuffled novelty values"),
            ("Material novelty dose", "larger registered γ or a per-probe bonus"),
            ("More seed pairs", "main and control with new seeds"),
            ("No-legality-credit ablation", "task reward without the legality credit"),
            ("Stronger untrained baselines", "longer token budget or a reasoning prompt; no updates"),
            ("Byte-level TinyStories scratch study", "separate study, frozen before it runs"),
        )),
    ]


def _bars(axis, pilot: dict, continuation: dict, fontsize: float) -> None:
    """Grouped primary-split accuracy with 95% intervals, both studies on one zero-based axis."""
    studies = [(pilot, f"Pilot, gen {_generation(pilot)}\n{_split(pilot)} set"),
               (continuation, f"Continuation, gen {_generation(continuation)}\n{_split(continuation)} set")]
    width, upper = 0.26, 0.0
    for offset, name in zip((-width, 0.0, width), ORDER, strict=True):
        for position, (summary, _) in enumerate(studies):
            method = summary["methods"][name][_split(summary)]
            low, high = method["interval"]
            upper = max(upper, high)
            axis.bar(position + offset, method["accuracy"], width, color=COLORS[name], label=NAMES[name] if position == 0 else None,
                     yerr=[[method["accuracy"] - low], [high - method["accuracy"]]], capsize=6)
            axis.text(position + offset, high, _percent(method["accuracy"]), ha="center", va="bottom", fontsize=fontsize * 0.8)
    axis.set_xticks(range(len(studies)), [label for _, label in studies], fontsize=fontsize)
    axis.set_ylim(0, 1.2 * upper)
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.tick_params(axis="y", labelsize=fontsize * 0.85)
    axis.set_ylabel("Greedy exact accuracy (95% interval)", fontsize=fontsize)
    axis.legend(fontsize=fontsize * 0.85, loc="upper left", frameon=False)
    axis.grid(axis="y", alpha=0.2)


def _takeaways(pilot: dict, continuation: dict) -> list[str]:
    """Short generated sentences shared by the X card and the poster."""
    c, cs = continuation, _split(continuation)
    original, main = c["methods"]["original"][cs], _forms(c, "main")
    return [
        f"No detectable benefit from novelty: main − control {_pp(c['primary'])} at generation {_generation(c)}, "
        f"{_pp(pilot['primary'])} at generation {_generation(pilot)}.",
        f"Both ES arms beat the original model ({_accuracy(c, 'original')} → {_accuracy(c, 'main')} and "
        f"{_accuracy(c, 'reward_only')}), partly by answering briefly: the original hit the token cap on "
        f"{original['truncated']} of {original['n']} responses.",
        f"By generation {_generation(c)}, {main['correct_subtraction_only']} of {main['correct']} correct main answers "
        "use only subtraction.",
        f"Novelty supplied {100 * _dose(c)['mean_share']:.2f}% of each applied update on average.",
    ]


def _text(axis, title: str, lines: list[str], *, width: int, fontsize: float, top: float = 1.0) -> float:
    """Write a titled bullet list downwards from `top`; return the axes height just below it.

    Each block is placed under the measured extent of the previous one (Artist.get_window_extent:
    https://matplotlib.org/stable/api/_as_gen/matplotlib.artist.Artist.get_window_extent.html ), so wrapped
    lines never overlap, however many there are.
    """
    renderer, inverse = axis.figure.canvas.get_renderer(), axis.transAxes.inverted()

    def below(artist) -> float:
        return artist.get_window_extent(renderer).transformed(inverse).y0

    y = below(axis.text(0, top, title, fontsize=fontsize * 1.25, weight="bold", va="top", transform=axis.transAxes)) - 0.015
    for line in lines:
        wrapped = textwrap.fill(line, width=width, initial_indent="• ", subsequent_indent="  ")
        y = below(axis.text(0, y, wrapped, fontsize=fontsize, va="top", transform=axis.transAxes, linespacing=1.3)) - 0.012
    return y - 0.03


def plot_x_post(pilot: dict, continuation: dict, output: Path) -> None:
    """A 16:9 card that summarizes the whole study for an X/Twitter post."""
    fig = plt.figure(figsize=(16, 9))
    fig.text(0.04, 0.95, "Does rewarding correct-but-different answers help\nevolution strategies fine-tune a language model?",
             fontsize=30, weight="bold", va="top")
    fig.text(0.04, 0.79, f"Full-weight ES on {continuation['model_id']} · synthetic Countdown arithmetic · "
             "one seed pair, continued from the pilot", fontsize=16, color="#4b5563")
    _bars(fig.add_axes((0.06, 0.12, 0.45, 0.6)), pilot, continuation, 15)
    _text(fig.add_axes((0.56, 0.12, 0.41, 0.6), frame_on=False, xticks=[], yticks=[]), "Findings",
          _takeaways(pilot, continuation), width=46, fontsize=17)
    fig.text(0.04, 0.03, f"{REPOSITORY.removeprefix('https://')} · problem-bootstrap intervals, conditional on one training seed",
             fontsize=12, color="#4b5563")
    fig.savefig(output, dpi=100)
    plt.close(fig)


def plot_poster(pilot: dict, continuation: dict, config: dict, architecture: Path, output: Path) -> None:
    """A landscape conference-poster summary: question, method, results, diagnostics and limitations."""
    fig = plt.figure(figsize=(24, 16))
    grid = fig.add_gridspec(3, 4, height_ratios=(0.5, 4, 4), width_ratios=(1.1, 1, 1, 1.05), hspace=0.25, wspace=0.3,
                            left=0.03, right=0.98, top=0.97, bottom=0.06)
    band = fig.add_subplot(grid[0, :], frame_on=False, xticks=[], yticks=[])
    band.text(0, 0.95, "Correct-Response Novelty in Full-Weight LLM Evolution Strategies", fontsize=36, weight="bold", va="top")
    band.text(0, 0.05, f'Libor "Burny" Burian · Hypercurious Lab · {report_date().date().isoformat()} · '
              f"{REPOSITORY.removeprefix('https://')}", fontsize=19, color="#4b5563")
    intro = fig.add_subplot(grid[1:, 0], frame_on=False, xticks=[], yticks=[])
    y = _text(intro, "Question", [
        "Does adding a bonus for correct answers that differ from earlier correct answers help evolution strategies (ES) "
        "fine-tune every weight of a language model?"], width=46, fontsize=16)
    y = _text(intro, "Method", [
        f"Each generation samples {config['population']} Gaussian perturbations of all weights (σ = {config['sigma']}).",
        "An exact arithmetic grader scores each candidate on shared prompts; rewards are z-scored across the population.",
        f"Main arm: add γ = {config['novelty_weight']} × nearest-neighbour novelty of correct probe answers "
        "(frozen MiniLM embeddings). Control: task reward only.",
        f"Update: θ ← θ + (α/N) Σ W_i ε_i with α = {config['alpha']}.",
    ], width=46, fontsize=16, top=y)
    _text(intro, "Evaluation", [
        f"Primary endpoint: greedy accuracy of the final checkpoint on held-out problems ({_split(pilot)} set for the pilot, "
        f"a {_split(continuation)} set for the continuation).",
        "Paired problem-bootstrap 95% intervals, conditional on one training seed.",
        "Baseline: the original pretrained model. Matched control: reward-only ES with the same seeds and prompts.",
    ], width=46, fontsize=16, top=y)
    method = fig.add_subplot(grid[1, 1:3], frame_on=False, xticks=[], yticks=[])
    method.imshow(plt.imread(architecture))  # The diagram carries its own title.
    _bars(fig.add_subplot(grid[2, 1]), pilot, continuation, 15)
    shares = 100 * np.array([share or 0.0 for share in _dose(continuation)["share_by_generation"]])
    mean_share = 100 * (_dose(continuation)["mean_share"] or 0.0)
    dose = fig.add_subplot(grid[2, 2])
    dose.bar(range(1, len(shares) + 1), shares, color=COLORS["main"])
    dose.axhline(mean_share, color="#444f9a", linestyle="--", label=f"mean {mean_share:.2f}%")
    dose.set(ylim=(0, 1.15 * max(shares.max(), 0.01)), xlim=(0.5, len(shares) + 0.5))
    dose.set_xlabel("Generation", fontsize=15)
    dose.set_ylabel("Novelty share of applied update (%)", fontsize=15)
    dose.set_title("The novelty term was a small part of each update", fontsize=17, weight="bold")
    dose.xaxis.set_major_locator(MaxNLocator(integer=True))
    dose.legend(fontsize=14, frameon=False)
    forms = fig.add_subplot(grid[1, 3])
    labels, only, other = [], [], []
    for summary, study in ((pilot, f"gen {_generation(pilot)}"), (continuation, f"gen {_generation(continuation)}")):
        for name in ("reward_only", "main"):
            counts = _forms(summary, name)
            labels.append(f"{SHORT[name]}, {study}")
            only.append(counts["correct_subtraction_only"])
            other.append(counts["correct"] - counts["correct_subtraction_only"])
    forms.barh(labels, only, color="#9a3b3b", label="subtraction only")
    forms.barh(labels, other, left=only, color="#8fa9c2", label="other forms")
    forms.set_xlabel("Correct greedy answers on the primary split", fontsize=14)
    forms.set_title("Correct answers by form", fontsize=17, weight="bold")
    forms.tick_params(labelsize=13)
    forms.legend(fontsize=13, frameon=False, loc="lower right")
    end = fig.add_subplot(grid[2, 3], frame_on=False, xticks=[], yticks=[])
    y = _text(end, "Findings", _takeaways(pilot, continuation), width=42, fontsize=15)
    _text(end, "Limitations", [
        "One training seed per arm, synthetic arithmetic only, and an embedding proxy for novelty.",
        "Problem-bootstrap intervals exclude seed variability; later seeds and ablations need new registrations.",
    ], width=42, fontsize=15, top=y)
    fig.savefig(output, dpi=100)
    plt.close(fig)


def animate_training(run_dir: Path, title: str, output: Path, fps: int = 8) -> bool:
    """Animate both arms' per-generation population statistics and candidate weights; False if records are missing."""
    arms = {arm: read_json(run_dir / arm / "metrics.json", []) for arm in ("reward_only", "main")}
    if not all(arms.values()):
        return False
    generations = min(len(rows) for rows in arms.values())
    rows = {arm: values[:generations] for arm, values in arms.items()}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    every = [row for values in rows.values() for row in values]
    x = [row["generation"] for row in rows["main"]]
    quality_max = max(row["quality"] for row in every)
    accuracy_max = max(row["accuracy"] for row in every)
    candidate_x = [v for row in every for v in row["candidate_quality"]]
    candidate_y = [v for row in every for v in row["candidate_weights"]]

    def padded(values: list[float]) -> tuple[float, float]:
        low, high = min(values), max(values)
        pad = 0.05 * (high - low or 1.0)
        return low - pad, high + pad

    axes[0].set(xlim=(0.5, x[-1] + 0.5), ylim=(0, 1.15 * quality_max or 1), xlabel="Generation",
                ylabel="Mean task reward", title="Population mean task reward")
    axes[1].set(xlim=(0.5, x[-1] + 0.5), ylim=(0, 1.15 * accuracy_max or 1), xlabel="Generation",
                ylabel="Exact accuracy", title="Population accuracy on training prompts")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[2].set(xlim=padded(candidate_x), ylim=padded(candidate_y), xlabel="Candidate task reward",
                ylabel="Applied update weight W_i")
    lines, dots = {}, {}
    for arm in rows:
        label = NAMES[arm]
        lines[arm] = (axes[0].plot([], [], color=COLORS[arm], label=label)[0],
                      axes[1].plot([], [], color=COLORS[arm], label=label)[0])
        dots[arm] = axes[2].scatter([], [], s=22, color=COLORS[arm], alpha=0.75, label=label)
    for axis in axes:
        axis.grid(alpha=0.2)
    for axis in axes[:2]:
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[2].legend(fontsize=9, loc="upper left")
    fig.suptitle(f"{title}: perturbed-candidate statistics on training prompts, not held-out accuracy", fontsize=12)

    def draw(frame: int) -> None:
        g = min(frame, generations - 1)
        for arm, values in rows.items():
            lines[arm][0].set_data(x[: g + 1], [row["quality"] for row in values[: g + 1]])
            lines[arm][1].set_data(x[: g + 1], [row["accuracy"] for row in values[: g + 1]])
            dots[arm].set_offsets(np.column_stack((values[g]["candidate_quality"], values[g]["candidate_weights"])))
        axes[2].set_title(f"Generation {x[g]}: one point per candidate")

    output.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, draw, frames=generations + HOLD_FRAMES).save(output, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    return True


def incomplete(summaries: dict[str, dict | None]) -> list[str]:
    """Studies that lack a summary, a held-out primary result for some condition, or the paired primary contrast."""
    missing = []
    for slug, summary in summaries.items():
        methods = (summary or {}).get("methods", {})
        if not summary or not summary.get("primary") or any(
                "accuracy" not in methods.get(name, {}).get(_split(summary), {}) for name in ORDER):
            missing.append(slug)
    return missing


def write_overview(output_root: Path, run_dirs: dict[str, Path]) -> None:
    """Refresh the README overview blocks and write the summary figures from both studies' records."""
    summaries = {slug: read_json(output_root / "reports/summaries" / f"{slug}.json", None) for slug in STUDIES}
    if missing := incomplete(summaries):
        # Unfinished studies are reported, not hidden: the blocks say so instead of keeping stale completed results.
        note = f"\n_Overview not generated: held-out results are incomplete for {', '.join(missing)}._\n"
        for label in BLOCKS:
            replace_generated_block(output_root / "README.md", label, note)
        print(note.strip())
        return
    pilot, continuation = summaries["pilot"], summaries["continuation-seed0-gen100"]
    configs = [json.loads(Path(f"configs/{name}.json").read_text(encoding="utf-8")) for name in ("pilot", "continuation")]
    if any(configs[0][key] != configs[1][key] for key in ES_KEYS):
        raise ValueError("The overview assumes identical ES settings in both studies")
    config = configs[0]
    figures = output_root / "reports/figures"
    (figures / "overview").mkdir(parents=True, exist_ok=True)
    readme = output_root / "README.md"
    replace_generated_block(readme, "HIGHLIGHTS", highlights(pilot, continuation, config))
    replace_generated_block(readme, "EXAMPLES", examples_block(pilot, continuation, load_witnesses(), config))
    replace_generated_block(readme, "RUN MATRIX", "\n" + markdown_table(run_matrix(pilot, continuation, config)) + "\n")
    plot_x_post(pilot, continuation, figures / "overview/x-post.png")
    architecture = figures / "architecture.png"
    plot_poster(pilot, continuation, config, architecture if architecture.exists() else Path("reports/figures/architecture.png"),
                figures / "overview/poster.png")
    for slug, title in (("pilot", "Pilot"), ("continuation-seed0-gen100", "Continuation")):
        if slug in run_dirs:
            animate_training(run_dirs[slug], title, figures / ("" if slug == "pilot" else slug) / "training.gif")
