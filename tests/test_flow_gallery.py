import json

from PIL import Image
import pytest

from tools.flow_gallery import build_gallery


SVG = '<svg viewBox="0 0 512 512" xmlns="http://www.w3.org/2000/svg"><path d="M 80 80 L 430 80 L 430 430 L 80 430 Z" fill="#111" fill-rule="evenodd"/></svg>'


def make_run(directory, count):
    directory.mkdir()
    sampling_rows = []
    eval_rows = []
    for i in range(count):
        name = f"sample_{i:04d}.svg"
        (directory / name).write_text(SVG, encoding="utf-8")
        sampling_rows.append({"index": i, "svg": name, "target_strokes": 32 if i == 0 else None})
        eval_rows.append({
            "index": i, "svg": name, "well_formed": i != 1,
            "shape": {"well_formed": i != 1, "failure_reasons": ["specks"] if i == 1 else []},
            "novelty": {"nearest_char": "字", "nearest_codepoint": 23383, "max_iou": 0.4},
            "reader": {"top5_mass": 0.82, "top5": [{"syllable": "zì", "prob": 0.11}]},
            "inventive": i != 2, "readable": i == 0,
            "coherence": {"is_coherent": True, "complexity_band": "long_tail"},
        })
    (directory / "sampling.json").write_text(json.dumps({"samples": {"samples": sampling_rows}}), encoding="utf-8")
    (directory / "eval_summary.json").write_text(json.dumps({"samples": eval_rows}), encoding="utf-8")
    (directory / "samples_sdf.pt").write_bytes(b"fixture")


def test_three_input_gallery_combines_24_from_each_source(tmp_path):
    inputs = []
    for i in range(3):
        directory = tmp_path / f"run-{i}"
        make_run(directory, 24)
        inputs.append(directory)
    out_dir = tmp_path / "explicit-output"
    html_path, sheet_path = build_gallery(inputs, out_dir)
    html = html_path.read_text(encoding="utf-8")
    assert html.count("<article class=\"card") == 72
    assert "Run 1 · #0000 · target 32+ strokes" in html
    assert "Top prediction</b> zì 0.110" in html
    assert "Reader top-five mass</b> 0.820" in html
    assert "Contour</b> coherent · long tail" in html
    assert "Predictions and diagnostics are tentative model outputs" in html
    assert "overlap IoU 0.400" in html
    assert "Cutoff pass</b> no" in html
    assert "Readable</b> yes" in html
    assert "run-0" not in html
    assert "Run 3 · #0023" in html
    assert "data-filter=\"inventive\"" in html
    assert "data-filter=\"readable\"" in html
    assert "data-filter=\"failure\"" in html
    assert "data-filter=\"high-perimeter\"" in html
    assert "data-filter=\"strokes-17-plus\"" in html
    image = Image.open(sheet_path)
    assert image.size == (8 * 344, 9 * 340)


def test_single_256_gallery_keeps_all_samples_and_uses_16_columns(tmp_path):
    directory = tmp_path / "run-256"
    make_run(directory, 256)
    # An explicit output directory is honoured regardless of environment settings.
    out_dir = tmp_path / "chosen-output"
    html_path, sheet_path = build_gallery([directory], out_dir)
    assert html_path.parent == out_dir
    assert html_path.read_text(encoding="utf-8").count("<article class=\"card") == 256
    assert Image.open(sheet_path).size == (16 * 344, 16 * 340)


def test_missing_svg_and_evaluation_records_are_errors(tmp_path):
    directory = tmp_path / "broken"
    make_run(directory, 2)
    (directory / "eval_summary.json").write_text(json.dumps({"samples": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="no evaluation record"):
        build_gallery([directory], tmp_path / "out")

    make_run2 = tmp_path / "broken-svg"
    make_run(make_run2, 1)
    (make_run2 / "sample_0000.svg").unlink()
    with pytest.raises(FileNotFoundError, match="SVG is missing"):
        build_gallery([make_run2], tmp_path / "out2")
