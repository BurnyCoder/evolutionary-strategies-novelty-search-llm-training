"""README overview blocks and summary figures come from recorded summaries, never typed numbers.

Local context: these tests drive `novelty_es.overview` with the committed per-study summaries and
small synthetic metric files. Global context: `novelty-es report-all` calls `write_overview` after both
studies are reported, so every number in the README's generated blocks traces to a results file.
"""

import json
import re
import shutil
from fractions import Fraction
from pathlib import Path

from PIL import Image

from novelty_es.overview import (
    BLOCKS,
    HOLD_FRAMES,
    answer_cell,
    comparison_table,
    example_table,
    expression_value,
    highlights,
    load_witnesses,
    run_matrix,
    write_overview,
)
from novelty_es.reporting import _percent, refresh_readme, replace_generated_block, result_table

SUMMARIES = Path("reports/summaries")


def _summaries() -> tuple[dict, dict]:
    """Load the committed pilot and continuation summaries that every presentation reads."""
    read = lambda name: json.loads((SUMMARIES / f"{name}.json").read_text(encoding="utf-8"))  # noqa: E731
    return read("pilot"), read("continuation-seed0-gen100")


def test_replace_generated_block_only_touches_marked_text(tmp_path):
    """Hand-written text around a marker pair survives; missing markers leave the file unchanged."""
    path = tmp_path / "README.md"
    path.write_text("intro\n<!-- BEGIN GENERATED X -->\nold\n<!-- END GENERATED X -->\noutro\n", encoding="utf-8")
    assert replace_generated_block(path, "X", "\nnew\n")
    assert path.read_text(encoding="utf-8") == "intro\n<!-- BEGIN GENERATED X -->\nnew\n<!-- END GENERATED X -->\noutro\n"
    assert not replace_generated_block(path, "MISSING", "ignored")
    assert "ignored" not in path.read_text(encoding="utf-8")


def test_committed_readme_result_blocks_match_the_committed_summaries(tmp_path):
    """Refreshing the README from the committed summaries reproduces its result blocks byte for byte."""
    readme = tmp_path / "README.md"
    shutil.copyfile("README.md", readme)
    for summary in _summaries():
        refresh_readme(readme, summary, result_table(summary))
    assert readme.read_text(encoding="utf-8") == Path("README.md").read_text(encoding="utf-8")


def test_readme_numbers_live_only_in_generated_blocks():
    """Percentages outside generated blocks would be hand-typed results, which the protocol forbids."""
    text = Path("README.md").read_text(encoding="utf-8")
    for label in BLOCKS + ("CONTINUATION RESULTS", "PILOT RESULTS"):
        assert f"<!-- BEGIN GENERATED {label} -->" in text and f"<!-- END GENERATED {label} -->" in text
    prose = re.sub(r"<!-- BEGIN GENERATED (.+?) -->.*?<!-- END GENERATED \1 -->", "", text, flags=re.DOTALL)
    prose = re.sub(r"95% intervals?", "", prose)  # The registered confidence level is a method setting, not a result.
    assert not re.findall(r"\d+(?:\.\d+)?\s?%", prose)


def test_highlights_and_comparisons_quote_the_recorded_estimates():
    """Each headline number is formatted from the summary fields that the reports also use."""
    pilot, continuation = _summaries()
    config = json.loads(Path("configs/pilot.json").read_text(encoding="utf-8"))
    text = highlights(pilot, continuation, config)
    split = continuation["primary_split"]
    for name in ("original", "main", "reward_only"):
        assert _percent(continuation["methods"][name][split]["accuracy"]) in text
    primary = continuation["primary"]
    assert f"{100 * primary['difference']:+.2f} pp" in text and f"{100 * primary['low']:+.2f}" in text
    assert f"{100 * continuation['methods']['main']['training_observations']['treatment_strength']['mean_share']:.2f}%" in text
    table = comparison_table(continuation)
    assert table[0][1:4] == ["Original (baseline)", "Reward-only ES (control)", "Novelty ES (main)"]
    primary_row = table[1]
    assert "no detectable difference" in primary_row[4]  # The recorded main-minus-control interval includes zero.
    assert "higher" in primary_row[5]  # The recorded main-minus-original interval excludes zero.


def test_highlights_does_not_swap_main_and_control_truncation_counts():
    """Distinct main vs reward_only truncation counts must render under their own arm labels."""
    pilot, continuation = _summaries()
    config = json.loads(Path("configs/pilot.json").read_text(encoding="utf-8"))
    split = continuation["primary_split"]
    continuation["methods"]["main"][split]["truncated"] = 7
    continuation["methods"]["reward_only"][split]["truncated"] = 19
    text = highlights(pilot, continuation, config)
    assert "on 7 (main) and 19 (control)" in text


def test_examples_use_fixed_order_witnesses_and_exact_values():
    """The first fixed problems appear with their private witness, never chosen by outcome."""
    pilot, continuation = _summaries()
    witnesses = load_witnesses()
    table = example_table(continuation, witnesses, 8, max_new_tokens=128)
    first = continuation["examples"]["main"][0]
    assert table[1][1] == f"{first['numbers']} → {first['target']}"
    assert witnesses[first["problem_id"]] in table[1][2]
    assert len(table) == 9 and table[1][0] == "1"
    assert expression_value("(38-(30-46))") == Fraction(54)
    assert expression_value("7/2") == Fraction(7, 2)
    assert example_table(pilot, witnesses, 2, max_new_tokens=128)[1][1].startswith(str(pilot["examples"]["main"][0]["numbers"]))


def test_answer_cells_escape_markdown_and_label_failures():
    """Table cells cannot break Markdown and distinguish correct, legal-wrong and capped responses."""
    correct = answer_cell({"correct": True, "valid": True, "expression": "46 - (30 - 38)", "response": "", "truncated": False}, 128)
    assert correct.startswith("`46 - (30 - 38)` = 54") and "correct" in correct
    wrong = answer_cell({"correct": False, "valid": True, "expression": "7 / 2", "response": "", "truncated": False}, 128)
    assert "= 7/2" in wrong and "wrong" in wrong
    capped = answer_cell({"correct": False, "valid": False, "expression": "", "response": "a|b\n`c`" + "x" * 99,
                          "truncated": True}, 128)
    assert "\\|" in capped and "\n" not in capped and "`c`" not in capped and "128-token cap" in capped
    assert len(capped) < 120


def test_run_matrix_reads_configs_and_marks_planned_runs():
    """ES settings and generation counts come from the frozen configs and summaries."""
    pilot, continuation = _summaries()
    config = json.loads(Path("configs/pilot.json").read_text(encoding="utf-8"))
    rows = run_matrix(pilot, continuation, config)
    text = json.dumps(rows, ensure_ascii=False)
    assert f"σ={config['sigma']}" in text and f"N={config['population']}" in text
    assert f"{continuation['continuation']['parent_generation']} → {continuation['continuation']['target_generation']}" in text
    assert sum("not started" in row[-1] for row in rows) >= 4


def test_write_overview_creates_figures_gifs_and_blocks(tmp_path):
    """One call stages the X post, the poster, one GIF per study and the README blocks."""
    shutil.copytree(SUMMARIES, tmp_path / "reports/summaries")
    shutil.copyfile("README.md", tmp_path / "README.md")
    (tmp_path / "reports/figures").mkdir(parents=True, exist_ok=True)
    shutil.copyfile("reports/figures/architecture.png", tmp_path / "reports/figures/architecture.png")
    runs = {}
    for slug, generations in (("pilot", 3), ("continuation-seed0-gen100", 4)):
        run = tmp_path / "runs" / slug
        for arm, shift in (("main", 0.01), ("reward_only", 0.0)):
            rows = [{"generation": g, "quality": 0.1 * g, "accuracy": 0.02 * g, "candidate_quality": [0.1 * g, 0.2 * g],
                     "candidate_weights": [-1.0, 1.0 + shift]} for g in range(1, generations + 1)]
            (run / arm).mkdir(parents=True)
            (run / arm / "metrics.json").write_text(json.dumps(rows), encoding="utf-8")
        runs[slug] = run
    write_overview(tmp_path, runs)
    for name in ("x-post.png", "poster.png"):
        assert (tmp_path / "reports/figures/overview" / name).stat().st_size > 10_000
    for path, generations in ((tmp_path / "reports/figures/training.gif", 3),
                              (tmp_path / "reports/figures/continuation-seed0-gen100/training.gif", 4)):
        with Image.open(path) as gif:
            # Pillow merges identical consecutive frames, so the held final frame may count once.
            assert generations <= gif.n_frames <= generations + HOLD_FRAMES
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert readme.count("<!-- BEGIN GENERATED") == len(BLOCKS) + 2
    assert "Novelty ES (main)" in readme


def test_write_overview_marks_an_unfinished_study_instead_of_failing(tmp_path):
    """A study without held-out control results yields explicit incomplete blocks, no figures and no exception."""
    shutil.copytree(SUMMARIES, tmp_path / "reports/summaries")
    shutil.copyfile("README.md", tmp_path / "README.md")
    path = tmp_path / "reports/summaries/continuation-seed0-gen100.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["methods"]["reward_only"].pop(summary.get("primary_split", "test"))
    summary["primary"] = None
    path.write_text(json.dumps(summary), encoding="utf-8")
    write_overview(tmp_path, {})
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert readme.count("Overview not generated: held-out results are incomplete for continuation-seed0-gen100") == len(BLOCKS)
    assert not (tmp_path / "reports/figures/overview").exists()
