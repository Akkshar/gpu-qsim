// nanobind bindings: the low-level `qsim._qsim` module. The friendly API (Circuit builder,
// statevector(), sample_counts(), expectation()) is in python/qsim/__init__.py on top of this.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <complex>
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "qsim/circuit.hpp"
#include "qsim/cpu_statevector.hpp"
#include "qsim/fusion.hpp"
#ifdef QSIM_HAS_CUDA
#include "qsim/cuda_statevector.hpp"
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace {

// Hand a std::vector to NumPy without copying: the array owns the vector through a capsule.
template <class T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> to_numpy(std::vector<T>&& v) {
  auto* heap = new std::vector<T>(std::move(v));
  nb::capsule owner(heap, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  return nb::ndarray<nb::numpy, T, nb::ndim<1>>(heap->data(), {heap->size()}, owner);
}

template <class T>
std::vector<std::complex<T>> amplitudes(const qsim::CpuStateVector<T>& sv) {
  return {sv.amps().begin(), sv.amps().end()};
}
#ifdef QSIM_HAS_CUDA
template <class T>
std::vector<std::complex<T>> amplitudes(const qsim::CudaStateVector<T>& sv) {
  return sv.download();
}
#endif

// A state plus the generator its measurements draw from: a fresh one per call would repeat the draw.
template <class SV>
struct PyState : SV {
  using SV::SV;
  std::mt19937_64 rng{1};  // fixed seed, so runs stay reproducible
};

// Run a blocking C++ call without the GIL. It is held again on return, for building the NumPy array.
template <class F>
auto unlocked(F&& f) {
  nb::gil_scoped_release release;
  return f();
}

template <class SV>
void bind_statevector(nb::module_& m, const char* name, const char* doc) {
  using S = PyState<SV>;  // lambdas throughout: SV itself isn't a registered type
  nb::class_<S>(m, name, doc)
      .def(nb::init<int>(), "num_qubits"_a)
      .def_prop_ro("num_qubits", [](const S& s) { return s.num_qubits(); })
      .def("reset", [](S& s) { s.reset(); }, "Back to |0...0>.")
      .def("run_kernels",
           [](const S& s) {
             qsim::RunKernels runs;  // the CPU has none
             if constexpr (requires { s.run_kernels(); }) runs = s.run_kernels();
             nb::dict d;
             d["chains"] = runs.chains;
             d["reversal"] = runs.reversal;
             d["diagonal"] = runs.diagonal;
             d["tiles"] = runs.tiles;
             d["slow_doubles"] = runs.slow_doubles;
             return d;
           },
           "The runs of ops that run() does in one launch, as keyword arguments for fuse and pass_cost.")
      .def("run", [](S& s, const qsim::Circuit& c) { s.run(c); }, "circuit"_a,
           nb::call_guard<nb::gil_scoped_release>(), "Apply every op of a compiled circuit (state is not reset first).")
      .def("amplitudes", [](const S& s) { return to_numpy(unlocked([&] { return amplitudes(s); })); },
           "All 2^n amplitudes as a NumPy array; index bit i = qubit i (Qiskit order).")
      .def("probabilities", [](const S& s) { return to_numpy(unlocked([&] { return s.probabilities(); })); })
      .def("norm_squared", [](const S& s) { return unlocked([&] { return s.norm_squared(); }); })
      .def("sample",
           [](const S& s, int shots, std::uint64_t seed) {
             return to_numpy(unlocked([&] { return s.sample(shots, seed); }));
           },
           "shots"_a, "seed"_a = 1, "Basis-state indices drawn from |amplitude|^2; the state is unchanged.")
      .def("expectation",
           [](const S& s, const std::vector<std::string>& paulis) {
             std::vector<qsim::PauliString> strings;
             for (const std::string& text : paulis) strings.push_back(qsim::parse_pauli(text, s.num_qubits()));
             return unlocked([&] { return s.expectation(std::span<const qsim::PauliString>(strings)); });
           },
           "paulis"_a, "<psi|P|psi> for each Pauli string, such as \"X0 Y2 Z5\"; the state is unchanged.")
      .def("measure",
           [](S& s, int qubit, std::optional<std::uint64_t> seed) {
             return unlocked([&] {
               if (seed) s.rng.seed(*seed);
               return s.measure(qubit, s.rng);
             });
           },
           "qubit"_a, "seed"_a = nb::none(),
           "Measure one qubit: returns 0 or 1, collapses and renormalises. seed reseeds this state's generator.");
}

}  // namespace

NB_MODULE(_qsim, m) {
  m.doc() = "qsim: hand-written CUDA state-vector quantum circuit simulator (low-level bindings)";

  nb::class_<qsim::Circuit>(m, "CompiledCircuit", "A parsed circuit: qubit count plus a list of ops.")
      .def_ro("num_qubits", &qsim::Circuit::num_qubits)
      .def("__len__", [](const qsim::Circuit& c) { return c.ops.size(); })
      .def("pass_cost", [](const qsim::Circuit& c, bool chains, bool reversal, bool diagonal, bool tiles,
                           bool slow_doubles) {
             return qsim::pass_cost(c, {chains, reversal, diagonal, tiles, slow_doubles});
           },
           "chains"_a = false, "reversal"_a = false, "diagonal"_a = false, "tiles"_a = false,
           "slow_doubles"_a = false,
           "Estimated full passes over the state: 1 per op (32 with 6 targets), halved by each control, "
           "phase-gate target or swap on qubits 2 and up. The flags count runs of ops that the GPU does in one launch, if that is "
           "cheaper: phase chains, the swaps that reverse all the qubits, diagonal gates, and 1-target gates "
           "on ten qubits. For the values a simulator object uses, pass **sv.run_kernels().")
      .def("__repr__", [](const qsim::Circuit& c) {
        return "<CompiledCircuit " + std::to_string(c.num_qubits) + " qubits, " + std::to_string(c.ops.size()) +
               " ops>";
      });

  m.def("parse_qc", [](const std::string& text) { return qsim::parse_circuit(text); }, "text"_a,
        "Parse qsim's .qc text format.");
  m.def("parse_qasm", [](const std::string& text) { return qsim::parse_qasm(text); }, "text"_a,
        "Parse an OpenQASM 2.0 program (qelib1.inc gates; measure/barrier ignored).");
  m.def("load", &qsim::load_circuit, "path"_a, "Load a .qc or OpenQASM 2.0 file (detected by content).");
  m.def(
      "fuse",
      [](const qsim::Circuit& c, int max_qubits, const std::string& mode, bool chains, bool reversal, bool diagonal,
         bool tiles, bool slow_doubles) {
        qsim::FusionStrategy s = qsim::FusionStrategy::Best;
        if (mode == "commute") s = qsim::FusionStrategy::Commuting;
        else if (mode == "inorder") s = qsim::FusionStrategy::InOrder;
        else if (mode != "best") throw std::invalid_argument("mode must be 'best', 'commute' or 'inorder'");
        return qsim::fuse_circuit(c, max_qubits, s, {chains, reversal, diagonal, tiles, slow_doubles});
      },
      "circuit"_a, "max_qubits"_a = 5, "mode"_a = "best", "chains"_a = false, "reversal"_a = false,
      "diagonal"_a = false, "tiles"_a = false, "slow_doubles"_a = false,
      "Merge gates into dense blocks of at most max_qubits qubits (exact; fewer passes over the state). "
      "The flags plan around runs of ops that the GPU does in one launch: for a simulator object sv, pass "
      "**sv.run_kernels().");

  bind_statevector<qsim::CpuStateVector<float>>(m, "CpuStateVectorF32", "CPU reference simulator, complex64.");
  bind_statevector<qsim::CpuStateVector<double>>(m, "CpuStateVectorF64", "CPU reference simulator, complex128.");
#ifdef QSIM_HAS_CUDA
  bind_statevector<qsim::CudaStateVector<float>>(m, "CudaStateVectorF32", "CUDA simulator, complex64.");
  bind_statevector<qsim::CudaStateVector<double>>(m, "CudaStateVectorF64", "CUDA simulator, complex128.");
  m.attr("has_cuda") = true;
#else
  m.attr("has_cuda") = false;
#endif
}
