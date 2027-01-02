// qsim_cli — run a circuit (.qc or OpenQASM 2.0) on the CPU reference or the GPU backend.
//
//   qsim_cli <circuit.qc|circuit.qasm> [--gpu] [--f32 | --f64] [--fuse K] [--fuse-mode M]
//            [--kernel auto|shuffle|direct|smem] [--shots N] [--seed S] [--reps N] [--dump out.bin]
//            [--chains on|off] [--profile-ops] [--norm] [--amps i,j,k] [--max-blocks N] [--ceiling GBS]
//            [--json out.json] [--reversal on|off] [--diagonal on|off] [--tiles on|off] [--expect "Z0 Z1"]
//
// --shots samples N measurements of all qubits from the final state and prints the counts as
// bitstrings, qubit n-1 first (Qiskit's order). --dump writes the final state as raw little-endian
// complex128 (2^n values, real then imaginary), which tests/qiskit_check.py compares against Qiskit.
// Timing is the median over --reps runs; on the GPU it covers launching every op and waiting for the
// last one (state reset excluded).
// --chains off launches every phase gate by itself, instead of each run of them that shares a qubit as one.
// Chains are for the GPU with --kernel auto; fusion then plans around them.
// --reversal off does the same for swaps that together reverse all the qubits, as at the end of a QFT,
// --diagonal off for runs of diagonal gates, and --tiles off for runs of 1-target gates on ten qubits.
// --norm prints the final state's sum of |amp|^2, --amps single amplitudes and --expect the expectation
// value of a Pauli string; none of them downloads the state. Give --expect once per string. --json writes
// the run's settings, timings and any asked-for norm/amps/expectation values as one JSON object. In it,
// launches and pass_cost are the GPU's plan (plan.hpp), and sample_ms and expect_ms are medians over --reps.

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "qsim/circuit.hpp"
#include "qsim/cpu_statevector.hpp"
#include "qsim/fusion.hpp"
#include "qsim/plan.hpp"
#ifdef QSIM_HAS_CUDA
#include "qsim/cuda_statevector.hpp"
#endif

namespace {

constexpr double kGpuCeilingGBs = 358.0;  // measured on this laptop, on AC (BENCH.md, M0)

enum class KernelChoice { Auto, Shuffle, Direct, Smem };

struct Options {
  const char* dump = nullptr;
  bool gpu = false, prof = false;
  int reps = 1, shots = 0;
  std::uint64_t seed = 1;
  KernelChoice kernel = KernelChoice::Auto;
  bool chains = true;  // asked for; see run_kernels
  bool reversal = true;  // the same
  bool diagonal = true;
  bool tiles = true;
  bool slow_doubles = false;  // see qsim::RunKernels; only set for --gpu --f64
  bool norm = false;
  std::vector<std::uint64_t> amps;
  std::vector<std::string> expect;  // Pauli strings, as typed
  unsigned max_blocks = 0;  // 0: the backend's default
  double ceiling = 0;       // 0: not given
  const char* json = nullptr;
};

// What the run will use of them: only the GPU has these kernels, and only --kernel auto picks them.
qsim::RunKernels run_kernels(const Options& o) {
  if (!o.gpu || o.kernel != KernelChoice::Auto) return {};
  return {.chains = o.chains, .reversal = o.reversal, .diagonal = o.diagonal, .tiles = o.tiles,
          .slow_doubles = o.slow_doubles};
}

// The parts of the JSON report known before the run.
struct Source {
  const char* path = nullptr;
  std::size_t input_ops = 0;
  int fuse = 0;
  const char* fuse_mode = "best";
  double fusion_ms = 0;
};

template <class T> void sync(qsim::CpuStateVector<T>&) {}
template <class T> void configure(qsim::CpuStateVector<T>&, const Options&) {}
template <class T> std::string device_of(const qsim::CpuStateVector<T>&) { return "cpu"; }
template <class T> unsigned blocks_of(const qsim::CpuStateVector<T>&) { return 0; }
template <class T> double touched_share(const qsim::CpuStateVector<T>&, const qsim::Op& op) {
  return 1.0 / double(std::uint64_t{1} << op.controls.size());
}
template <class T> double touched_share(const qsim::CpuStateVector<T>& sv, const qsim::Circuit& c) {
  double share = 0;
  for (const auto& op : c.ops) share += touched_share(sv, op);
  return share;
}
// The percentage is left out unless there is a ceiling to compare with.
template <class T> double ceiling_of(const qsim::CpuStateVector<T>&, const Options& o) { return o.ceiling; }
template <class T>
std::vector<std::complex<T>> amplitudes(const qsim::CpuStateVector<T>& sv) {
  return {sv.amps().begin(), sv.amps().end()};
}

#ifdef QSIM_HAS_CUDA
template <class T> void sync(qsim::CudaStateVector<T>& sv) { sv.synchronize(); }
template <class T> void configure(qsim::CudaStateVector<T>& sv, const Options& o) {
  const KernelChoice k = o.kernel;
  sv.set_multi_target_kernel(k == KernelChoice::Shuffle  ? qsim::MultiTargetKernel::Shuffle
                             : k == KernelChoice::Direct ? qsim::MultiTargetKernel::Direct
                             : k == KernelChoice::Smem   ? qsim::MultiTargetKernel::DirectShared
                                                         : qsim::MultiTargetKernel::Auto);
  sv.set_phase_chains(o.chains);
  sv.set_reversal(o.reversal);
  sv.set_diagonal_runs(o.diagonal);
  sv.set_tiles(o.tiles);
  sv.set_max_blocks(o.max_blocks);
}
template <class T> std::string device_of(const qsim::CudaStateVector<T>& sv) { return sv.device_name(); }
template <class T> unsigned blocks_of(const qsim::CudaStateVector<T>& sv) { return sv.max_blocks(); }
template <class T> double touched_share(const qsim::CudaStateVector<T>& sv, const qsim::Op& op) {
  return sv.touched_share(op);
}
template <class T> double touched_share(const qsim::CudaStateVector<T>& sv, const qsim::Circuit& c) {
  return sv.touched_share(c);
}
template <class T> double ceiling_of(const qsim::CudaStateVector<T>& sv, const Options& o) {
  if (o.ceiling > 0) return o.ceiling;
  return sv.is_hip() ? 0.0 : kGpuCeilingGBs;  // the default was measured on an NVIDIA GPU
}
template <class T>
std::vector<std::complex<T>> amplitudes(const qsim::CudaStateVector<T>& sv) {
  return sv.download();
}
#endif

// --profile-ops: run the circuit once more, waiting after every op, and report where the time goes,
// grouped by op shape (name, targets, controls). Each op's time includes one host-device round trip
// (~10-20 us), negligible next to the multi-millisecond ops this is meant for. Runs that
// share a launch don't show up here: every op runs by itself.
template <class SV>
void profile_ops(SV& sv, const qsim::Circuit& c) {
  using amp_t = typename SV::amp_t;
  struct Row {
    std::string key;
    int count = 0;
    double ms = 0, bytes = 0;
  };
  std::vector<Row> rows;
  auto key_of = [](const qsim::Op& op) {
    std::string k = op.name + " t{";
    for (std::size_t i = 0; i < op.targets.size(); ++i) k += (i ? "," : "") + std::to_string(op.targets[i]);
    k += "}";
    if (!op.controls.empty()) {
      k += " c{";
      for (std::size_t i = 0; i < op.controls.size(); ++i) k += (i ? "," : "") + std::to_string(op.controls[i]);
      k += "}";
    }
    return k;
  };
  sv.reset();
  sync(sv);
  double total = 0;
  for (const auto& op : c.ops) {
    const auto t0 = std::chrono::steady_clock::now();
    sv.apply(op);
    sync(sv);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    total += ms;
    const std::string k = key_of(op);
    auto it = std::find_if(rows.begin(), rows.end(), [&](const Row& r) { return r.key == k; });
    if (it == rows.end()) it = rows.insert(rows.end(), Row{k});
    it->count += 1;
    it->ms += ms;
    it->bytes += 2.0 * double(sv.size()) * sizeof(amp_t) * touched_share(sv, op);
  }
  std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.ms > b.ms; });
  std::printf("\nper-op profile (one synchronised run, %.1f ms total), top %zu of %zu shapes:\n", total,
              std::min<std::size_t>(rows.size(), 20), rows.size());
  std::printf("  %-40s %6s %10s %10s %8s %7s\n", "op", "count", "total ms", "avg ms", "GB/s", "share");
  for (std::size_t i = 0; i < rows.size() && i < 20; ++i) {
    const Row& r = rows[i];
    std::printf("  %-40s %6d %10.1f %10.3f %8.1f %6.1f%%\n", r.key.c_str(), r.count, r.ms, r.ms / r.count,
                r.bytes / (r.ms * 1e-3) / 1e9, 100.0 * r.ms / total);
  }
}

void print_counts(const std::vector<std::uint64_t>& samples, int n, std::uint64_t seed) {
  const int shots = static_cast<int>(samples.size());
  std::map<std::uint64_t, int> counts;
  for (std::uint64_t x : samples) ++counts[x];
  std::vector<std::pair<std::uint64_t, int>> rows(counts.begin(), counts.end());
  std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
    return a.second != b.second ? a.second > b.second : a.first < b.first;
  });
  std::printf("\ncounts (%d shots, seed %llu, %zu distinct outcomes; bitstring = qubit %d ... qubit 0)\n", shots,
              static_cast<unsigned long long>(seed), rows.size(), n - 1);
  for (std::size_t i = 0; i < rows.size() && i < 16; ++i) {
    std::string bits(static_cast<std::size_t>(n), '0');
    for (int q = 0; q < n; ++q)
      if ((rows[i].first >> q) & 1u) bits[static_cast<std::size_t>(n - 1 - q)] = '1';
    std::printf("  %s  %6d  (%.4f)\n", bits.c_str(), rows[i].second, double(rows[i].second) / shots);
  }
  if (rows.size() > 16) std::printf("  ... %zu more\n", rows.size() - 16);
}

std::string json_string(const std::string& s) {
  std::string out = "\"";
  for (const char ch : s) {
    if (ch == '"' || ch == '\\') {
      out += '\\';
      out += ch;
    } else if (static_cast<unsigned char>(ch) < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(ch)));
      out += buf;
    } else {
      out += ch;
    }
  }
  return out + "\"";
}

std::string json_number(double x) {
  if (!std::isfinite(x)) return "null";  // JSON has no NaN or inf
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.17g", x);
  return buf;
}

// Calls f `reps` times and gives the median time in ms.
template <class F>
double median_ms(int reps, F f) {
  std::vector<double> ms;
  for (int r = 0; r < reps; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    f();
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

template <class SV>
void run(const qsim::Circuit& c, const Options& o, const Source& src) {
  const std::size_t input_ops = src.input_ops;
  using amp_t = typename SV::amp_t;
  std::vector<qsim::PauliString> paulis;  // parsed first, so that a typing mistake doesn't cost a run
  for (const std::string& text : o.expect) paulis.push_back(qsim::parse_pauli(text, c.num_qubits));
  SV sv(c.num_qubits);
  configure(sv, o);
  std::vector<double> ms;
  for (int r = 0; r < o.reps; ++r) {
    sv.reset();
    sync(sv);
    const auto t0 = std::chrono::steady_clock::now();
    sv.run(c);
    sync(sv);
    const auto t1 = std::chrono::steady_clock::now();
    ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  const std::vector<double> in_order = ms;
  std::sort(ms.begin(), ms.end());
  const double med = ms[ms.size() / 2];

  std::printf("qubits %d   ops %zu   precision %s   backend %s\n", c.num_qubits, c.ops.size(),
              sizeof(amp_t) == 8 ? "f32" : "f64", o.gpu ? "gpu" : "cpu");
  std::printf("time   %.3f ms (median of %d, min %.3f, max %.3f)\n", med, o.reps, ms.front(), ms.back());
  // Bytes each op must move: read + write of every amplitude it touches. An op with c controls
  // touches only the 1/2^c of the state where all controls are 1, and the GPU's phase and swap kernels
  // half of that. A phase chain counts once, for half the state.
  const double bytes = 2.0 * double(sv.size()) * sizeof(amp_t) * touched_share(sv, c);
  const double gbs = c.ops.empty() ? 0.0 : bytes / (med * 1e-3) / 1e9;
  if (!c.ops.empty()) {
    const double per_op = med / double(c.ops.size());
    std::printf("per op %.4f ms   bandwidth %.1f GB/s (amplitudes touched, read+write)", per_op, gbs);
    const double ceiling = ceiling_of(sv, o);
    if (o.gpu && ceiling > 0) std::printf("   (%.0f%% of the %.0f GB/s ceiling)", 100.0 * gbs / ceiling, ceiling);
    std::printf("\n");
    if (input_ops != c.ops.size() && input_ops > 0)
      std::printf("per input op %.4f ms (%zu ops before fusion)\n", med / double(input_ops), input_ops);
  }

  double norm = 0;
  if (o.norm) {
    norm = sv.norm_squared();
    std::printf("norm %.17g\n", norm);
  }
  std::vector<std::complex<double>> amps;
  for (const std::uint64_t i : o.amps) {
    amps.emplace_back(sv.amplitude(i));
    std::printf("amp %llu %.17g %.17g\n", static_cast<unsigned long long>(i), amps.back().real(), amps.back().imag());
  }

  std::vector<double> expectation;
  double expect_ms = 0, sample_ms = 0;
  if (!paulis.empty())
    expect_ms = median_ms(o.reps, [&] { expectation = sv.expectation(std::span<const qsim::PauliString>(paulis)); });
  for (std::size_t i = 0; i < expectation.size(); ++i)
    std::printf("expect %s = %.17g\n", o.expect[i].c_str(), expectation[i]);

  std::vector<std::uint64_t> samples;
  if (o.shots > 0) sample_ms = median_ms(o.reps, [&] { samples = sv.sample(o.shots, o.seed); });

  if (o.json) {
    const qsim::RunKernels runs = run_kernels(o);
    const qsim::Plan plan = qsim::plan_runs(c.ops, c.num_qubits, runs);
    const auto flag = [](bool on) { return on ? "true" : "false"; };
    std::ofstream f(o.json, std::ios::binary);
    const std::u8string name = std::filesystem::path(src.path).filename().u8string();  // no directory
    static constexpr const char* kKernels[] = {"auto", "shuffle", "direct", "smem"};
    f << "{\"circuit\": " << json_string({name.begin(), name.end()}) << ", \"qubits\": " << c.num_qubits
      << ", \"input_ops\": " << input_ops << ", \"ops\": " << c.ops.size()
      << ", \"launches\": " << plan.pieces.size() << ", \"precision\": "
      << (sizeof(amp_t) == 8 ? "\"f32\"" : "\"f64\"") << ", \"backend\": " << (o.gpu ? "\"gpu\"" : "\"cpu\"")
      << ", \"device\": " << json_string(device_of(sv)) << ", \"kernel\": "
      << json_string(kKernels[static_cast<int>(o.kernel)]) << ", \"chains\": " << flag(runs.chains)
      << ", \"reversal\": " << flag(runs.reversal) << ", \"diagonal\": " << flag(runs.diagonal)
      << ", \"tiles\": " << flag(runs.tiles)
      << ", \"fuse\": " << src.fuse << ", \"fuse_mode\": "
      << json_string(src.fuse_mode) << ", \"pass_cost\": " << json_number(plan.cost)
      << ", \"fusion_ms\": " << json_number(src.fusion_ms) << ", \"max_blocks\": " << blocks_of(sv)
      << ", \"times_ms\": [";
    for (std::size_t i = 0; i < in_order.size(); ++i) f << (i ? ", " : "") << json_number(in_order[i]);
    f << "], \"bytes\": " << json_number(bytes) << ", \"gbs\": " << json_number(gbs);
    if (o.norm) f << ", \"norm\": " << json_number(norm);
    if (!o.amps.empty()) {
      f << ", \"amps\": [";
      for (std::size_t i = 0; i < amps.size(); ++i)
        f << (i ? ", " : "") << "{\"index\": " << o.amps[i] << ", \"re\": " << json_number(amps[i].real())
          << ", \"im\": " << json_number(amps[i].imag()) << "}";
      f << "]";
    }
    if (o.shots > 0) f << ", \"sample_ms\": " << json_number(sample_ms);
    if (!expectation.empty()) {
      f << ", \"expect_ms\": " << json_number(expect_ms) << ", \"expectation\": [";
      for (std::size_t i = 0; i < expectation.size(); ++i)
        f << (i ? ", " : "") << "{\"pauli\": " << json_string(o.expect[i]) << ", \"value\": "
          << json_number(expectation[i]) << "}";
      f << "]";
    }
    f << "}\n";
    f.close();
    if (!f) throw std::runtime_error(std::string("failed writing ") + o.json);
  }

  if (o.dump) {
    std::ofstream f(o.dump, std::ios::binary);
    for (const auto& a : amplitudes(sv)) {
      const double re = a.real(), im = a.imag();
      f.write(reinterpret_cast<const char*>(&re), sizeof re);
      f.write(reinterpret_cast<const char*>(&im), sizeof im);
    }
    if (!f) throw std::runtime_error(std::string("failed writing ") + o.dump);
  }
  if (o.shots > 0) print_counts(samples, c.num_qubits, o.seed);
  if (o.prof) profile_ops(sv, c);
}

// The setting behind an on|off option, or nullptr.
bool* switch_of(Options& o, const std::string& name) {
  if (name == "--chains") return &o.chains;
  if (name == "--reversal") return &o.reversal;
  if (name == "--diagonal") return &o.diagonal;
  if (name == "--tiles") return &o.tiles;
  return nullptr;
}

int usage() {
  std::fprintf(stderr,
               "usage: qsim_cli <circuit.qc|circuit.qasm> [--gpu] [--f32 | --f64] [--fuse K] [--fuse-mode M]\n"
               "                [--kernel auto|shuffle|direct|smem] [--shots N] [--seed S] [--reps N]\n"
               "                [--chains on|off] [--dump out.bin] [--profile-ops] [--norm] [--amps i,j,k]\n"
               "                [--max-blocks N] [--ceiling GBS] [--json out.json] [--reversal on|off]\n"
               "                [--diagonal on|off] [--tiles on|off] [--expect \"Z0 Z1\"]\n"
               "  --gpu        run on the GPU backend (default: CPU reference)\n"
               "  --fuse K     merge gates into dense blocks of at most K qubits (1..6)\n"
               "  --fuse-mode  best (default) | commute | inorder\n"
               "  --kernel     GPU kernel for 2-5 target ops: warp-shuffle, direct, or smem (direct with the\n"
               "               matrix in shared memory); default auto, which also runs phase gates and swaps on\n"
               "               kernels that touch only the amplitudes that change\n"
               "  --chains     on (default): one GPU launch per run of phase gates that share a qubit\n"
               "  --reversal   on (default): one GPU launch for swaps that together reverse all the qubits\n"
               "  --diagonal   on (default): one GPU launch per run of diagonal gates\n"
               "  --tiles      on (default): one GPU launch per run of 1-target gates on ten qubits\n"
               "  --shots N    sample N measurements of all qubits and print the counts\n"
               "  --profile-ops  also time every op individually, grouped by shape\n"
               "  --norm       print the sum of |amp|^2 of the final state\n"
               "  --amps LIST  print the amplitudes at these indices, comma separated\n"
               "  --expect P   print the expectation value of a Pauli string such as \"X0 Y2 Z5\" (can be repeated)\n"
               "  --max-blocks N  cap the GPU blocks per kernel launch (0 = default)\n"
               "  --ceiling GBS   bandwidth to quote a percentage of (default 358 with CUDA, none with HIP)\n"
               "  --json FILE  write the settings and results as one JSON object\n");
  return 2;
}

// The whole string as a number of type T.
template <class T>
bool parse_number(std::string_view s, T& out) {
  const auto r = std::from_chars(s.data(), s.data() + s.size(), out);
  return r.ec == std::errc{} && r.ptr == s.data() + s.size();
}

bool parse_indices(std::string_view s, std::vector<std::uint64_t>& out) {
  for (;;) {
    const std::size_t comma = s.find(',');
    std::uint64_t i = 0;
    if (!parse_number(s.substr(0, comma), i)) return false;
    out.push_back(i);
    if (comma == std::string_view::npos) return true;
    s.remove_prefix(comma + 1);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const char* path = nullptr;
  bool f32 = false;
  int fuse = 0;
  qsim::FusionStrategy fuse_mode = qsim::FusionStrategy::Best;
  Options o;
  for (int i = 1; i < argc; ++i) {
    const bool has_value = i + 1 < argc;
    if (!std::strcmp(argv[i], "--kernel") && has_value) {
      const char* v = argv[++i];
      if (!std::strcmp(v, "auto")) o.kernel = KernelChoice::Auto;
      else if (!std::strcmp(v, "shuffle")) o.kernel = KernelChoice::Shuffle;
      else if (!std::strcmp(v, "direct")) o.kernel = KernelChoice::Direct;
      else if (!std::strcmp(v, "smem")) o.kernel = KernelChoice::Smem;
      else return usage();
    } else if (!std::strcmp(argv[i], "--fuse-mode") && has_value) {
      const char* v = argv[++i];
      if (!std::strcmp(v, "best")) fuse_mode = qsim::FusionStrategy::Best;
      else if (!std::strcmp(v, "commute")) fuse_mode = qsim::FusionStrategy::Commuting;
      else if (!std::strcmp(v, "inorder")) fuse_mode = qsim::FusionStrategy::InOrder;
      else return usage();
    } else if (bool* on = switch_of(o, argv[i]); on && has_value) {
      const std::string v = argv[++i];
      if (v != "on" && v != "off") return usage();
      *on = v == "on";
    } else if (!std::strcmp(argv[i], "--amps") && has_value) {
      o.amps.clear();
      if (!parse_indices(argv[++i], o.amps)) return usage();
    } else if (!std::strcmp(argv[i], "--expect") && has_value) {
      o.expect.emplace_back(argv[++i]);
    } else if (!std::strcmp(argv[i], "--max-blocks") && has_value) {
      if (!parse_number(argv[++i], o.max_blocks)) return usage();
    } else if (!std::strcmp(argv[i], "--ceiling") && has_value) {
      if (!parse_number(argv[++i], o.ceiling) || !(o.ceiling > 0)) return usage();
    } else if (!std::strcmp(argv[i], "--json") && has_value) {
      o.json = argv[++i];
    } else if (!std::strcmp(argv[i], "--norm")) o.norm = true;
    else if (!std::strcmp(argv[i], "--f32")) f32 = true;
    else if (!std::strcmp(argv[i], "--f64")) f32 = false;
    else if (!std::strcmp(argv[i], "--gpu")) o.gpu = true;
    else if (!std::strcmp(argv[i], "--profile-ops")) o.prof = true;
    else if (!std::strcmp(argv[i], "--fuse") && has_value) fuse = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--shots") && has_value) o.shots = std::max(0, std::atoi(argv[++i]));
    else if (!std::strcmp(argv[i], "--seed") && has_value) o.seed = std::strtoull(argv[++i], nullptr, 10);
    else if (!std::strcmp(argv[i], "--reps") && has_value) o.reps = std::max(1, std::atoi(argv[++i]));
    else if (!std::strcmp(argv[i], "--dump") && has_value) o.dump = argv[++i];
    else if (argv[i][0] == '-') return usage();
    else if (!path) path = argv[i];
    else return usage();
  }
  if (!path) return usage();

  try {
    qsim::Circuit c = qsim::load_circuit(path);
    const std::size_t input_ops = c.ops.size();
#ifdef QSIM_HAS_CUDA
    if (o.gpu && !f32) o.slow_doubles = qsim::CudaStateVector<double>::slow_doubles();
#endif
    Source src{path, input_ops, fuse > 0 ? fuse : 0};
    src.fuse_mode = fuse_mode == qsim::FusionStrategy::Best        ? "best"
                    : fuse_mode == qsim::FusionStrategy::Commuting ? "commute"
                                                                    : "inorder";
    if (fuse > 0) {
      const auto t0 = std::chrono::steady_clock::now();
      c = qsim::fuse_circuit(c, fuse, fuse_mode, run_kernels(o));
      const auto t1 = std::chrono::steady_clock::now();
      const char* mode = fuse_mode == qsim::FusionStrategy::Best        ? "best of both"
                         : fuse_mode == qsim::FusionStrategy::Commuting ? "commute"
                                                                         : "inorder";
      src.fusion_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      std::printf("fusion %zu ops -> %zu ops (blocks of <= %d qubits, %s, cost %.1f passes), %.2f ms on the host\n",
                  input_ops, c.ops.size(), fuse, mode, qsim::pass_cost(c, run_kernels(o)),
                  src.fusion_ms);
    }
    if (o.gpu) {
#ifdef QSIM_HAS_CUDA
      if (f32) run<qsim::CudaStateVector<float>>(c, o, src);
      else run<qsim::CudaStateVector<double>>(c, o, src);
#else
      throw std::runtime_error("this build has no GPU backend (configure with QSIM_ENABLE_CUDA=ON or QSIM_ENABLE_HIP=ON)");
#endif
    } else {
      if (f32) run<qsim::CpuStateVector<float>>(c, o, src);
      else run<qsim::CpuStateVector<double>>(c, o, src);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
