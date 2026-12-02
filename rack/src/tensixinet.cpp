// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// tensixinet Rack: an embedded CPython host for the real tensixinet synthesizer.
#include <rack.hpp>
#include <Python.h>
#include <mutex>
#include <thread>
#include <atomic>
#include <vector>
#include <cstring>
#include <dlfcn.h>

using namespace rack;

extern Model *modelTensixinet;

namespace {

// Paths are discovered at startup from environment or defaults, never hard-wired to a home dir alone.
std::string envOr(const char *name, const char *fallback) {
	const char *v = std::getenv(name);
	return v && *v ? std::string(v) : std::string(fallback);
}

static const int N_INPUT_PORTS = 24;
static const char *INPUT_PORT_NAMES[N_INPUT_PORTS] = {
	"temperature", "power", "aiclk", "voltage", "gddr0", "gddr1", "gddr2", "gddr3",
	"gddr4", "gddr5", "gddr6", "gddr7", "ddr_status", "eth_links", "tensix", "pressure",
	"heartbeat", "temp_rate", "power_rate", "busy", "corr_errs", "uncorr_errs", "thermal_trips", "style"
};

struct Engine {
	std::mutex lock;
	bool ready = false;
	std::string error;
	std::string banner;

	void start() {
		std::lock_guard<std::mutex> guard(lock);
		if (ready || !error.empty()) return;
		std::string root = envOr("TENSIXINET_ROOT", "/home/ttuser/code/tensixinet");
		std::string site = envOr("TENSIXINET_SITE", "/home/ttuser/.tenstorrent-venv/lib/python3.12/site-packages");
		std::string dynload = envOr("TENSIXINET_DYNLOAD", "/usr/lib/python3.12/lib-dynload");
		std::string pylib = envOr("TENSIXINET_PYLIB", "/home/ttuser/.local/share/uv/python/cpython-3.12.12-linux-x86_64-gnu/lib/libpython3.12.so.1.0");
		if (!Py_IsInitialized()) {
			// Rack loads the plugin with dlopen(RTLD_LOCAL), which keeps the plugin's
			// NEEDED libpython out of the global symbol scope. When CPython's import
			// machinery later dlopens an extension .so (e.g. numpy), it resolves the
			// CPython runtime symbols against the global scope only, so a libpython that
			// was never loaded global leaves them unresolved (undefined symbol
			// PyObject_SelfIter, etc.). Load the same library explicitly with
			// RTLD_GLOBAL first so its symbols are available to every extension module.
			if (!dlopen(pylib.c_str(), RTLD_NOW | RTLD_GLOBAL)) {
				error = std::string("Failed to load libpython global: ") + dlerror();
				return;
			}
			PyStatus status;
			PyConfig config;
			PyConfig_InitIsolatedConfig(&config);
			PyConfig_SetString(&config, &config.program_name, L"Rack");
			PyConfig_SetString(&config, &config.home, L"/usr");
			config.site_import = 0;
			config.user_site_directory = 0;
			config.write_bytecode = 0;
			config.parse_argv = 0;
			status = Py_InitializeFromConfig(&config);
			PyConfig_Clear(&config);
			if (PyStatus_Exception(status)) {
				error = std::string("Python init failed: ") + (status.err_msg ? status.err_msg : "unknown");
				return;
			}
		}
		PyGILState_STATE gil = PyGILState_Ensure();
		PyObject *sysPath = PySys_GetObject("path");  // borrowed
		for (const char *p : {root.c_str(), site.c_str(), dynload.c_str()})
			PyList_Append(sysPath, PyUnicode_FromString(p));
		const char *code =
			"import numpy as np\n"
			"from tensixinet.rack.cv import RackBridge\n"
			"_tsx = RackBridge(chips=4, sample_rate=44100, source='mock')\n"
			"print('tensixinet Rack: Python bridge ready,', len(_tsx.readings), 'mock chips')";
		if (PyRun_SimpleString(code) != 0) {
			error = "Python bridge failed. Set TENSIXINET_ROOT and TENSIXINET_SITE to your Python environment.";
			banner = error;
		} else {
			ready = true;
			banner = "tensixinet Rack: embedded CPython, 4 mock chips";
		}
		PyGILState_Release(gil);
		// The thread that initialized CPython still holds the GIL. The render worker
		// cannot acquire it until this thread drops it.
		PyEval_SaveThread();
	}

	void setInputs(const std::vector<float> &values, int source) {
		if (!ready) return;
		PyGILState_STATE gil = PyGILState_Ensure();
		PyObject *d = PyDict_New();
		for (int i = 0; i < N_INPUT_PORTS && i < (int)values.size(); i++)
			PyDict_SetItemString(d, INPUT_PORT_NAMES[i], PyFloat_FromDouble(values[i]));
		PyObject *m = PyImport_AddModule("__main__");  // borrowed
		PyObject *dict = PyModule_GetDict(m);  // borrowed
		PyObject *bridge = PyDict_GetItemString(dict, "_tsx");  // borrowed
		if (bridge)
			PyObject_CallMethod(bridge, "set_params", "Oi", d, source);
		Py_DECREF(d);
		PyGILState_Release(gil);
	}

	// Pull the outgoing CV streams for the segment that was just rendered.
	bool streams(std::vector<std::vector<float>> &dst) {
		if (!ready) return false;
		PyGILState_STATE gil = PyGILState_Ensure();
		PyObject *m = PyImport_AddModule("__main__");
		PyObject *dict = PyModule_GetDict(m);
		PyObject *bridge = PyDict_GetItemString(dict, "_tsx");
		bool ok = false;
		if (bridge) {
			PyObject *r = PyObject_CallMethod(bridge, "cv_streams", nullptr);
			if (r && PySequence_Check(r)) {
				Py_ssize_t n = PySequence_Size(r);
				dst.clear();
				for (Py_ssize_t i = 0; i < n; i++) {
					PyObject *row = PySequence_GetItem(r, i);
					Py_buffer view;
					if (row && PyObject_GetBuffer(row, &view, PyBUF_SIMPLE) == 0) {
						const float *p = (const float *)view.buf;
						dst.emplace_back(p, p + view.len / (Py_ssize_t)sizeof(float));
						PyBuffer_Release(&view);
					}
					Py_XDECREF(row);
				}
				ok = true;
			}
			Py_XDECREF(r);
			if (PyErr_Occurred()) PyErr_Print();
		}
		PyGILState_Release(gil);
		return ok;
	}

	// Render one short segment from Python. The frame is an ndarray; copy it through the buffer protocol.
	bool render(float seconds, int segment, std::vector<float> &out) {
		if (!ready) return false;
		PyGILState_STATE gil = PyGILState_Ensure();
		PyObject *m = PyImport_AddModule("__main__");
		PyObject *dict = PyModule_GetDict(m);
		PyObject *bridge = PyDict_GetItemString(dict, "_tsx");
		bool ok = false;
		if (bridge) {
			PyObject *r = PyObject_CallMethod(bridge, "render", "fi", (double)seconds, segment);
			if (r) {
				PyObject *frame = PyTuple_GetItem(r, 0);
				if (frame) {
					Py_buffer view;
					if (PyObject_GetBuffer(frame, &view, PyBUF_SIMPLE) == 0) {
						const float *p = (const float *)view.buf;
						Py_ssize_t n = view.len / (Py_ssize_t)sizeof(float);
						out.assign(p, p + n);
						PyBuffer_Release(&view);
						ok = true;
					}
				}
				Py_DECREF(r);
			}
			if (PyErr_Occurred()) PyErr_Print();
		}
		PyGILState_Release(gil);
		return ok;
	}
};

static Engine &tsxEngine() {
	static Engine e;
	return e;
}

const int HP = 42;
const int PORTS = 24;
const std::vector<std::string> INPUT_NAMES = {
	"temperature", "power", "aiclk", "voltage", "gddr0", "gddr1", "gddr2", "gddr3",
	"gddr4", "gddr5", "gddr6", "gddr7", "ddr_status", "eth_links", "tensix", "pressure",
	"heartbeat", "temp_rate", "power_rate", "busy", "corr_errs", "uncorr_errs", "thermal_trips", "style"
};

// Panel coordinates in mm, shared by the widget placement and rack/res/tensixinet.svg.
// tests/rack/test_panel.py reads both files, so they cannot drift apart.
const float KNOB_X = 14.f, KNOB_FIRST_Y = 31.f, KNOB_STEP = 22.f, LED_Y = 141.f;
const float INPUT_X = 86.f, ATTEN_X = 105.f, INPUT_FIRST_Y = 20.f, INPUT_STEP = 5.6f;
const float AUDIO_X = 132.f, AUDIO_Y = 24.f;
const float CV_FIRST_X = 128.f, CV_STEP_X = 20.f, CV_FIRST_Y = 48.f, CV_STEP_Y = 13.f;
static float KNOB_Y(int i) { return KNOB_FIRST_Y + i * KNOB_STEP; }
static float INPUT_Y(int i) { return INPUT_FIRST_Y + i * INPUT_STEP; }
static float CV_X(int i) { return CV_FIRST_X + (i % 4) * CV_STEP_X; }
static float CV_Y(int i) { return CV_FIRST_Y + (i / 4) * CV_STEP_Y; }

struct Tensixinet : Module {
	enum ParamIds {
		SOURCE_KNOB, SEGMENT_KNOB, DURATION_KNOB, STYLE_KNOB, CHAOS_KNOB, FLOOR_KNOB,
		INPUT_ATTEN, OUT_ATTEN = INPUT_ATTEN + N_INPUT_PORTS, NUM_PARAMS = OUT_ATTEN + 2
	};
	enum InputIds { CV_INPUT, NUM_INPUTS = CV_INPUT + N_INPUT_PORTS };
	enum OutputIds { AUDIO_OUT, CTRL_OUT = AUDIO_OUT + 2, NUM_OUTPUTS = CTRL_OUT + 28 };
	enum LightIds { STATUS_LIGHT, NUM_LIGHTS = STATUS_LIGHT + 1 };

	std::atomic<int> pendingSegment{0};
	std::vector<float> pendingCV;
	std::mutex pendingLock;
	std::vector<float> frame;
	std::vector<std::vector<float>> streams;
	size_t playhead = 0;
	std::string status;
	std::thread worker;
	std::atomic<bool> running{true};

	Tensixinet() {
		config(NUM_PARAMS, NUM_INPUTS, NUM_OUTPUTS, NUM_LIGHTS);
		configParam(SOURCE_KNOB, 0.f, 3.f, 0.f, "Source", "", 0.f, 1.f);
		configParam(SEGMENT_KNOB, 0.f, 1.f, 0.f, "Segment", "", 0.f, 1.f);
		configParam(DURATION_KNOB, 0.1f, 2.f, 0.25f, "Segment length", "s");
		configParam(STYLE_KNOB, 0.f, 4.f, 0.f, "Style", "", 0.f, 1.f);
		configParam(CHAOS_KNOB, 0.f, 1.f, 0.5f, "Chaos", "%", 0.f, 100.f);
		configParam(FLOOR_KNOB, 0.f, 1.f, 0.2f, "Floor", "%", 0.f, 100.f);
		for (int i = 0; i < N_INPUT_PORTS; i++) {
			configParam(INPUT_ATTEN + i, 0.f, 1.f, 1.f, INPUT_PORT_NAMES[i], "%", 0.f, 100.f);
			configInput(CV_INPUT + i, INPUT_PORT_NAMES[i]);
		}
		for (int i = 0; i < 2; i++) configOutput(AUDIO_OUT + i, i == 0 ? "Audio L" : "Audio R");
		const char *cvNames[28] = {"CPU T", "CPU P", "CPU CLK", "CPU PRS", "Chip T", "Chip P", "Chip CLK", "Chip PRS",
			"Other T", "Other P", "Other CLK", "Other PRS", "Gong", "Lead V/oct", "Lead gate", "Lead velocity",
			"Quantus V/oct", "Quantus gate", "Quantus velocity", "Gong", "Snare", "Roll clock",
			"Roll 0", "Roll 1", "Roll 2", "Roll 3", "Roll 4", "Roll 5"};
		for (int i = 0; i < 28; i++) configOutput(CTRL_OUT + i, cvNames[i]);
		pendingCV.assign(INPUT_NAMES.size(), 0.f);
		tsxEngine().start();
		status = tsxEngine().error.empty() ? tsxEngine().banner : tsxEngine().error;
		worker = std::thread([this] {
			while (running.load()) {
				int seg = pendingSegment.load();
				std::vector<float> next;
				float seconds = params[DURATION_KNOB].getValue();
				if (tsxEngine().render(seconds, seg, next)) {
					std::lock_guard<std::mutex> g(pendingLock);
					frame = std::move(next);
					std::vector<std::vector<float>> cv;
					if (tsxEngine().streams(cv)) streams = std::move(cv);
					playhead = 0;
					status = "rendering";
				} else status = "render failed; see Rack log";
				std::this_thread::sleep_for(std::chrono::milliseconds(200));
			}
		});
	}

	~Tensixinet() {
		running.store(false);
		if (worker.joinable()) worker.join();
	}

	void process(const ProcessArgs &args) override {
		// Poll the patch cables into the Python bridge once per audio block.
		std::vector<float> voltages(INPUT_NAMES.size());
		bool changed = false;
		for (int i = 0; i < N_INPUT_PORTS; i++) {
			float v = inputs[CV_INPUT + i].getVoltage() * params[INPUT_ATTEN + i].getValue();
			voltages[i] = v;
			if (v != pendingCV[i]) changed = true;
		}
		if (changed) {
			tsxEngine().setInputs(voltages, (int)params[SOURCE_KNOB].getValue());
			std::lock_guard<std::mutex> g(pendingLock);
			pendingCV = voltages;
		}
		int seg = (int)params[SEGMENT_KNOB].getValue();
		if (seg != pendingSegment.load()) pendingSegment.store(seg);
		lights[STATUS_LIGHT].setSmoothBrightness(tsxEngine().ready ? 1.f : 0.f, args.sampleTime);
		if (!tsxEngine().ready || frame.empty()) return;
		std::lock_guard<std::mutex> g(pendingLock);
		if (playhead + 2 <= frame.size()) {
			outputs[AUDIO_OUT + 0].setVoltage(frame[playhead++] * 5.f);
			outputs[AUDIO_OUT + 1].setVoltage(frame[playhead++] * 5.f);
		}
		for (size_t i = 0; i < streams.size() && i < (size_t)(NUM_OUTPUTS - CTRL_OUT); i++)
			if (playhead > 0 && playhead - 1 < streams[i].size())
				outputs[CTRL_OUT + i].setVoltage(streams[i][playhead - 1]);
	}
};

struct TensixinetWidget : ModuleWidget {
	TensixinetWidget(Tensixinet *module) {
		setModule(module);
		setPanel(createPanel(asset::plugin(rack::plugin::getPlugin("tensixinet"), "res/tensixinet.svg")));
		addChild(createWidget<ScrewSilver>(Vec(RACK_GRID_WIDTH, 0)));
		addChild(createWidget<ScrewSilver>(Vec(box.size.x - 2 * RACK_GRID_WIDTH, 0)));
		const char *knobNames[6] = {"Source", "Segment", "Length", "Style", "Chaos", "Floor"};
		const int knobs[6] = {Tensixinet::SOURCE_KNOB, Tensixinet::SEGMENT_KNOB,
			Tensixinet::DURATION_KNOB, Tensixinet::STYLE_KNOB, Tensixinet::CHAOS_KNOB, Tensixinet::FLOOR_KNOB};
		for (int i = 0; i < 6; i++) {
			addParam(createParamCentered<RoundBlackKnob>(mm2px(Vec(KNOB_X, KNOB_Y(i))), module, knobs[i]));
			(void)knobNames;
		}
		addChild(createLightCentered<MediumLight<GreenLight>>(mm2px(Vec(KNOB_X, LED_Y)), module, Tensixinet::STATUS_LIGHT));
		for (int i = 0; i < N_INPUT_PORTS; i++) {
			addInput(createInputCentered<PJ301MPort>(mm2px(Vec(INPUT_X, INPUT_Y(i))), module, Tensixinet::CV_INPUT + i));
			addParam(createParamCentered<Trimpot>(mm2px(Vec(ATTEN_X, INPUT_Y(i))), module, Tensixinet::INPUT_ATTEN + i));
		}
		for (int i = 0; i < 2; i++)
			addOutput(createOutputCentered<PJ301MPort>(mm2px(Vec(AUDIO_X + i * 8.f, AUDIO_Y)), module, Tensixinet::AUDIO_OUT + i));
		for (int i = 0; i < 28; i++)
			addOutput(createOutputCentered<PJ301MPort>(mm2px(Vec(CV_X(i), CV_Y(i))), module, Tensixinet::CTRL_OUT + i));
	}
};

}  // namespace

Model *modelTensixinet = createModel<Tensixinet, TensixinetWidget>("Tensixinet");

extern "C" void init(rack::plugin::Plugin *plugin) {
	plugin->addModel(modelTensixinet);
	tsxEngine().start();
}
