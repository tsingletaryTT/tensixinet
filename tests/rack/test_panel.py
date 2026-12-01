# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Rack panel geometry: every widget must sit inside the drawn SVG, with a label.

The C++ module owns the layout; the SVG in rack/res is the drawing of that layout.
A test parses both, so a moved jack or a stale label turns it red. The old panel
drew inputs at one x and outputs beyond the right edge while the C++ placed them
elsewhere, which is why labels did not line up with the jacks.
"""
import ast
import re
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'rack/src/tensixinet.cpp'
SVG = ROOT / 'rack/res/tensixinet.svg'


@pytest.fixture(scope='module')
def layout():
    code = SRC.read_text()
    svg = SVG.read_text()
    hp = int(re.search(r'const int HP\s*=\s*(\d+)', code).group(1))
    width = float(re.search(r'width="([\d.]+)mm"', svg).group(1))
    knobs = re.findall(r'\b(KNOB_X|KNOB_FIRST_Y|KNOB_STEP|LED_Y|INPUT_X|ATTEN_X|INPUT_FIRST_Y|INPUT_STEP|CV_FIRST_X|CV_STEP_X|CV_FIRST_Y|CV_STEP_Y|AUDIO_X|AUDIO_Y)\s*=\s*([\d.]+)f', code)
    consts = {name: float(val) for name, val in knobs}
    return code, svg, hp, width, consts


def test_svg_panel_matches_the_cpp_module_width(layout):
    _, _, hp, width, _ = layout
    assert hp == 42
    assert width == pytest.approx(hp * 5.08, abs=0.01)


def test_every_widget_is_placed_from_named_coordinates(layout):
    code, _, _, _, _ = layout
    assert 'mm2px(Vec(KNOB_X, KNOB_Y(i)))' in code
    assert 'mm2px(Vec(INPUT_X, INPUT_Y(i)))' in code
    assert 'mm2px(Vec(ATTEN_X, INPUT_Y(i)))' in code
    assert 'mm2px(Vec(CV_X(i), CV_Y(i)))' in code
    assert 'mm2px(Vec(AUDIO_X + i * 8.f, AUDIO_Y))' in code


def test_svg_draws_every_knob_jack_and_its_label(layout):
    code, svg, _, width, c = layout
    for i in range(6):
        x, y = c['KNOB_X'], c['KNOB_FIRST_Y'] + i * c['KNOB_STEP']
        assert re.search(rf'<circle cx="{x:g}" cy="{y:g}"', svg), f'knob {i} missing'
        assert re.search(rf'<text x="[\d.]+" y="{y + 1:g}"', svg), f'knob {i} label missing'
    assert f'<circle cx="{c["KNOB_X"]:g}" cy="{c["LED_Y"]:g}"' in svg
    for i in range(24):
        y = c['INPUT_FIRST_Y'] + i * c['INPUT_STEP']
        for x in (c['INPUT_X'], c['ATTEN_X']):
            assert re.search(rf'<circle cx="{x:g}" cy="{y:g}"', svg), f'input {i} missing at {x},{y}'
            assert x + 2 < width
        assert re.search(rf'<text[^>]* y="{y + 1:g}"', svg), f'input {i} has no label'


def test_every_audio_and_cv_output_is_on_the_panel_and_labelled(layout):
    code, svg, _, width, c = layout
    names = re.search(r'const char \*cvNames\[28\] = \{(.*?)\};', code, re.S).group(1)
    names = [n.strip().strip('"') for n in names.split(',')]
    assert len(names) == 28
    for i in range(2):
        x = c['AUDIO_X'] + i * 8
        y = c['AUDIO_Y']
        assert re.search(rf'<circle cx="{x:g}" cy="{y:g}"', svg)
        assert re.search(rf'<text x="{x:g}" y="{y + 8:g}" ', svg)
    for i, name in enumerate(names):
        x, y = c['CV_FIRST_X'] + (i % 4) * c['CV_STEP_X'], c['CV_FIRST_Y'] + (i // 4) * c['CV_STEP_Y']
        assert x + 2 < width, f'output {i} off the panel'
        assert re.search(rf'<circle cx="{x:g}" cy="{y:g}"', svg), f'output {i} jack not drawn'
        assert re.search(rf'<text x="{x:g}" y="{y + 6:g}"[^>]*>{re.escape(name)}</text>', svg), f'output {i} label wrong'


def test_debug_instrumentation_is_gone():
    code = SRC.read_text()
    assert '/tmp/tsx_rack_debug.txt' not in code
    assert 'fopen(' not in code


def test_the_embedded_interpreter_releases_the_gil_for_the_worker():
    code = SRC.read_text()
    assert 'PyEval_SaveThread' in code, 'the render worker cannot acquire the GIL'
