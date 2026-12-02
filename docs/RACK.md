# VCV Rack plugin

`tensixinet/rack` is a VCV Rack 2 module that embeds the real Python synth. It does not
reimplement the devices: an embedded CPython renders the same `render_chorus` audio and
`chorus_score` events the command line and MIDI ports use. Everything runs locally; no
other installation of tensixinet or Python is needed once the paths are set.

## Build

It needs the Rack SDK 2.6.6 (or newer) and a CPython 3.12 built with shared libraries,
including the headers and the NumPy that comes with that Python. The `Makefile` takes
their locations from `RACK_DIR`, `PYTHON_INC`, `PYTHON_LIB` and `TENSIXINET_ROOT`:

```bash
cd rack
make RACK_DIR=~/code/vcv-cv-harness/RackSDK/Rack-SDK
```

The defaults in this checkout point at the local SDK, the uv-managed Python that installed
NumPy, and this repo's root. Override them if yours live elsewhere. Copy (or symlink) the
`rack/` folder into your Rack user directory as `plugins-lin-x64/tensixinet` (lowercase,
matching the `slug` in `plugin.json`):

```bash
ln -s "$PWD/rack" ~/.local/share/Rack2/plugins-lin-x64/tensixinet
```

Rack scans that version-scoped directory for plugins on start; the module then appears in
the browser's **Custom** section. Its visibility comes purely from that scan — the VCV
catalog (`api.vcvrack.com`) lists only official plugins and has no bearing on custom ones.
If it is not there, check the directory name and that `plugin.json` and `plugin.so` are
present in it.

When you open the module the plugin embeds CPython and imports NumPy. Rack loads every
plugin with `dlopen(RTLD_LOCAL)`, which would leave the plugin's linked `libpython` out of
the global symbol scope that CPython's import machinery searches when it loads NumPy's
`.so` — surfacing as `undefined symbol: PyObject_SelfIter` (or another CPython runtime
symbol) on first use. The plugin now works around this itself: before initialising
CPython it loads the same `libpython` explicitly with `RTLD_GLOBAL`, so the symbols are
available to every extension module. No `LD_PRELOAD` step is needed.

The `libpython` it loads is set by `TENSIXINET_PYLIB`, which defaults to the uv-managed
CPython 3.12 the `Makefile` links against. If your environment uses a different CPython,
set it to that `libpython*.so` (the one the plugin is linked against, by full path).

The module needs `TENSIXINET_ROOT` (the repo root) and `TENSIXINET_SITE`
(the `site-packages` containing NumPy and tensixinet's dependencies) if the compiled-in
defaults are not right for your machine.

## What the module does

- A worker thread renders short stereo segments (`DURATION_KNOB`, 0.1-2 s, default 0.25 s)
  from four mock chips by default. It reads 24 CV inputs, one per chip reading family, with
  an attenuator at each input that blends patched CV over the hardware reading. A `SOURCE`
  knob selects the source (`mock` or `hardware`) and a `STYLE` knob narrows the patch.
- The 28 CV outputs carry the same `Score` the audio came from: control voltages for
  temperature, power, clock and pressure; pitched jacks (1 V/octave) for the lead and
  ttquantus, each with a gate and velocity jack; and trigger pulses for the gong, snare
  and ttrollz clock and lanes. Patch them anywhere: other modules can supply CV back to
  the 24 inputs, closing the loop between a patch and the chips.
- The panel is 42 HP. Its SVG and the C++ widget coordinates come from one table in
  `src/tensixinet.cpp`; `tests/rack/test_panel.py` parses both, so moving a jack or
  changing a label without redrawing the SVG turns a test red.

The mock source needs no Tenstorrent hardware and no lease. Selecting `hardware` reads
telemetry with `tt-smi -s` only; it never opens a chip, so it is read-only.

## Verifying

```bash
cd .. && python3 -m pytest -q tests/rack    # bridge, CV routing and panel geometry
```

For a real-engine check, create a patch `patch.json` with a `Tensixinet` module and a Core
audio interface, cable outputs 0 and 1 to the interface's inputs, pack it as
`tar --zstd -cf test.vcv patch.json`, clear Rack's autosave and start Rack with the
patch. The panel, module instantiation and audio can then be checked from the log and a
captured audio sink. Both were checked on 2026-11-30: the module loaded, its worker
rendered frames, and 3 s captured from Rack's audio interface measured peak 0.072 and
RMS 0.017 (non-silent).
