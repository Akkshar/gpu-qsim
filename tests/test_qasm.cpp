// OpenQASM 2.0 import: every case compares the state from QASM with the state from equivalent .qc text.
//   Run: qsim_tests "[qasm]"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <complex>
#include <numbers>
#include <string>
#include <vector>

#include "max_diff.hpp"
#include "qsim/circuit.hpp"
#include "qsim/cpu_statevector.hpp"

using Catch::Matchers::ContainsSubstring;

namespace {

std::vector<std::complex<double>> state(const qsim::Circuit& c) {
  qsim::CpuStateVector<double> sv(c.num_qubits);
  sv.run(c);
  return {sv.amps().begin(), sv.amps().end()};
}

double diff(const std::string& qasm, const std::string& qc) {
  const auto a = state(qsim::parse_qasm(qasm)), b = state(qsim::parse_circuit(qc));
  REQUIRE(a.size() == b.size());
  return max_diff(a, b);
}

const std::string hdr = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";
std::string num(double x) {
  char b[40];
  std::snprintf(b, sizeof b, "%.17g", x);
  return b;
}

}  // namespace

TEST_CASE("QASM: basic circuit, comments, ignored statements", "[qasm]") {
  const std::string q = "// Bell pair\n" + hdr +
                        "qreg q[2];\ncreg c[2];\nh q[0];   // superpose\ncx q[0], q[1];\nbarrier q;\n"
                        "measure q -> c;\n";
  CHECK(qsim::looks_like_qasm(q));
  CHECK_FALSE(qsim::looks_like_qasm("qubits 2\nh 0"));
  CHECK(diff(q, "qubits 2\nh 0\ncx 0 1") < 1e-15);
}

TEST_CASE("QASM: parameter expressions", "[qasm]") {
  const double pi = std::numbers::pi;
  const std::string q = hdr +
                        "qreg q[1];\nrz(pi/2) q[0];\nrx(-2*pi/3) q[0];\nry(pi^2/10) q[0];\n"
                        "u3(sqrt(2), cos(pi/3)+1, -(1.5e-1)) q[0];\nu1(ln(exp(0.25))) q[0];\nu2(0, pi) q[0];\n";
  const std::string qc = "qubits 1\nrz " + num(pi / 2) + " 0\nrx " + num(-2 * pi / 3) + " 0\nry " +
                         num(pi * pi / 10) + " 0\nu3 " + num(std::sqrt(2.0)) + " " + num(std::cos(pi / 3) + 1) +
                         " -0.15 0\np 0.25 0\nu3 " + num(pi / 2) + " 0 " + num(pi) + " 0";
  CHECK(diff(q, qc) < 1e-14);
}

TEST_CASE("QASM: several registers, broadcasting", "[qasm]") {
  // First register is the lowest qubits: a -> 0,1 and b -> 2,3,4.
  CHECK(diff(hdr + "qreg a[2];\nqreg b[3];\nx b[1];\nh a;\ncx a[1], b[2];\n",
             "qubits 5\nx 3\nh 0\nh 1\ncx 1 4") < 1e-15);
  // Two-register broadcast pairs up indices.
  CHECK(diff(hdr + "qreg a[2];\nqreg b[2];\nh a;\ncx a, b;\n", "qubits 4\nh 0\nh 1\ncx 0 2\ncx 1 3") < 1e-15);
}

TEST_CASE("QASM: gates translated specially", "[qasm]") {
  // sx twice is X; sxdg undoes sx.
  CHECK(diff(hdr + "qreg q[1];\nsx q[0];\nsx q[0];\n", "qubits 1\nx 0") < 1e-15);
  CHECK(diff(hdr + "qreg q[1];\nh q[0];\nsx q[0];\nsxdg q[0];\n", "qubits 1\nh 0") < 1e-15);
  // rzz(t) = exp(-i t/2 Z(x)Z): on |++> compare with the explicit diagonal.
  const double t = 0.7;
  const std::string m = " " + num(std::cos(t / 2)) + " " + num(-std::sin(t / 2)) + " 0 0 0 0 0 0" + "  0 0 " +
                        num(std::cos(t / 2)) + " " + num(std::sin(t / 2)) + " 0 0 0 0" + "  0 0 0 0 " +
                        num(std::cos(t / 2)) + " " + num(std::sin(t / 2)) + " 0 0" + "  0 0 0 0 0 0 " +
                        num(std::cos(t / 2)) + " " + num(-std::sin(t / 2));
  CHECK(diff(hdr + "qreg q[2];\nh q;\nrzz(0.7) q[0], q[1];\n", "qubits 2\nh 0\nh 1\nmat 2 0 1" + m) < 1e-14);
  // id / u0 do nothing; CX and U are the built-in spellings.
  CHECK(diff(hdr + "qreg q[2];\nU(0.3,0.2,0.1) q[0];\nid q[1];\nCX q[0],q[1];\n",
             "qubits 2\nu3 0.3 0.2 0.1 0\ncx 0 1") < 1e-15);
  // controlled rotations and cu3
  CHECK(diff(hdr + "qreg q[2];\nh q;\ncrx(0.4) q[0],q[1];\ncry(0.5) q[1],q[0];\ncu3(0.1,0.2,0.3) q[0],q[1];\n",
             "qubits 2\nh 0\nh 1\ncrx 0.4 0 1\ncry 0.5 1 0\ncu3 0.1 0.2 0.3 0 1") < 1e-15);
}

TEST_CASE("QASM: errors name the statement", "[qasm]") {
  using qsim::parse_qasm;
  CHECK_THROWS_WITH(parse_qasm("qreg q[1];"), ContainsSubstring("OPENQASM 2.0"));
  CHECK_THROWS_WITH(parse_qasm("OPENQASM 3.0;"), ContainsSubstring("only OpenQASM 2"));
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg q[1];\nfoo q[0];"), ContainsSubstring("statement 4") &&
                                                                    ContainsSubstring("unsupported gate 'foo'"));
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg q[1];\nh q[3];"), ContainsSubstring("out of range"));
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg q[2];\ncx q[0];"), ContainsSubstring("takes 2 qubit(s)"));
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg q[1];\nrz q[0];"), ContainsSubstring("takes 1 parameter(s)"));
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg q[1];\nrz(pi/) q[0];"), ContainsSubstring("expression"));
  CHECK_THROWS_WITH(parse_qasm(hdr + "gate my a { h a; }\nqreg q[1];"), ContainsSubstring("custom gate"));
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg q[1];\ncreg c[1];\nif(c==1) x q[0];"), ContainsSubstring("if"));
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg q[1];\nreset q[0];"), ContainsSubstring("reset"));
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg q[1];\nh q[0]"), ContainsSubstring("missing ';'"));
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg a[2];\nqreg b[3];\ncx a, b;"), ContainsSubstring("same size"));
}

TEST_CASE("QASM: broadcasting registers of different sizes", "[qasm]") {
  using qsim::parse_qasm;
  // A register of size 1 is still a register: it doesn't stretch to match a bigger one (as in Qiskit).
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg a[1];\nqreg b[3];\ncx a, b;"), ContainsSubstring("same size"));
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg a[3];\nqreg b[1];\ncx a, b;"), ContainsSubstring("same size"));
  CHECK(diff(hdr + "qreg a[1];\nqreg b[3];\nh a;\ncx a[0], b;\n", "qubits 4\nh 0\ncx 0 1\ncx 0 2\ncx 0 3") < 1e-15);
  CHECK(diff(hdr + "qreg a[1];\nqreg b[1];\nh a;\ncx a, b;\n", "qubits 2\nh 0\ncx 0 1") < 1e-15);
}

TEST_CASE("QASM: unary minus binds looser than ^", "[qasm]") {
  const double pi = std::numbers::pi;
  auto rz = [](const std::string& expr, double want) {
    INFO(expr);
    const auto c = qsim::parse_qasm(hdr + "qreg q[1];\nrz(" + expr + ") q[0];");
    const auto w = qsim::parse_circuit("qubits 1\nrz " + num(want) + " 0");
    REQUIRE(c.ops.size() == 1);
    CHECK(max_diff(c.ops[0].matrix, w.ops[0].matrix) < 1e-14);
  };
  rz("-pi^2/10", -(pi * pi) / 10);
  rz("-2^2", -4);
  rz("(-2)^2", 4);
  rz("2^-1", 0.5);
  rz("-(-1)", 1);
  rz("3*-2", -6);
  rz("--1", 1);
  rz("2^3^2/100", 5.12);  // right-associative: 2^9
}

TEST_CASE("QASM: a gate after a measurement of its qubit is rejected", "[qasm]") {
  using qsim::parse_qasm;
  const std::string h = hdr + "qreg q[2];\ncreg c[2];\n";
  CHECK_THROWS_WITH(parse_qasm(h + "measure q[0] -> c[0];\nx q[0];"),
                    ContainsSubstring("statement 6") && ContainsSubstring("mid-circuit measurement is not supported"));
  CHECK_THROWS_WITH(parse_qasm(h + "measure q -> c;\ncx q[1], q[0];"), ContainsSubstring("mid-circuit"));
  CHECK_THROWS_WITH(parse_qasm(h + "measure q[1] -> c[1];\nh q;"), ContainsSubstring("mid-circuit"));
  CHECK_NOTHROW(parse_qasm(h + "h q[0];\nmeasure q -> c;"));
  CHECK_NOTHROW(parse_qasm(h + "measure q[0] -> c[0];\nx q[1];\nbarrier q;\nmeasure q[0] -> c[1];\n"));
}

TEST_CASE("QASM: malformed sizes and operands are rejected", "[qasm]") {
  using qsim::parse_qasm;
  const std::string h = hdr + "qreg q[2];\n";
  for (const char* bad : {"x q[1+1];", "x q[0] q[1];", "x q[1.9];", "x q[0abc];", "x q[1;", "x q1];", "x q[1]];",
                          "x q[[1];", "x q[];", "x q[-1];", "x q[99999999999999999999];", "x q[0],;",
                          "cx q[0],,q[1];", "rz(1,) q[0];"}) {
    INFO(bad);
    CHECK_THROWS_WITH(parse_qasm(h + bad), ContainsSubstring("qasm statement 4"));
  }
  for (const char* bad : {"qreg r[3x];", "qreg r[abc];", "qreg r[2;", "qreg r2];", "qreg r[2]];", "qreg r;",
                          "qreg r[0];", "qreg 2r[1];", "creg c[abc];", "creg c[0];", "creg c;", "creg q[2];"}) {
    INFO(bad);
    CHECK_THROWS_WITH(parse_qasm(h + bad), ContainsSubstring("qasm statement 4"));
  }
  CHECK_THROWS_WITH(parse_qasm(h + "cx q[0],q[0];"),
                    ContainsSubstring("qasm statement 4") && ContainsSubstring("used twice"));
  CHECK_THROWS_WITH(parse_qasm(h + "cx q, q;"), ContainsSubstring("qasm statement 4"));
  CHECK_NOTHROW(parse_qasm(h + "x q [ 1 ] ;"));
}

TEST_CASE("QASM: a missing semicolon never drops a statement", "[qasm]") {
  using qsim::parse_qasm;
  const std::string h = hdr + "qreg q[2];\ncreg c[2];\n";
  for (const char* bad : {"h q[0]\nh q[1];", "creg d[2]\nh q[0];", "qreg r[2]\nh q[0];", "barrier q\ncx q[0],q[1];",
                          "measure q[0] -> c[0]\nx q[1];"}) {
    INFO(bad);
    CHECK_THROWS_WITH(parse_qasm(h + bad), ContainsSubstring("qasm statement 5"));
  }
  CHECK_THROWS_WITH(parse_qasm("OPENQASM 2.0\nqreg r[1];\nqreg q[1];"), ContainsSubstring("qasm statement 1"));
}

TEST_CASE("QASM: measure and barrier are checked", "[qasm]") {
  using qsim::parse_qasm;
  const std::string h = hdr + "qreg q[2];\ncreg c[2];\ncreg d[3];\ncreg meas[2];\n";
  for (const char* bad :
       {"measure q[2] -> c[0];", "measure q[0] -> c[2];", "measure r[0] -> c[0];", "measure q[0] -> e[0];",
        "measure c[0] -> c[0];", "measure q[0] -> q[0];", "measure q[0];", "measure q -> d;", "measure q -> c[0];",
        "measure q[0] -> c;", "barrier;", "barrier r;", "barrier q[2];", "barrier c;"}) {
    INFO(bad);
    CHECK_THROWS_WITH(parse_qasm(h + bad), ContainsSubstring("qasm statement 7"));
  }
  CHECK_NOTHROW(parse_qasm(h + "barrier q[0],q[1];\nbarrier q;\nmeasure q[0] -> meas[0];\nmeasure q->c;"));
}

TEST_CASE("QASM: size and nesting limits, non-finite parameters", "[qasm]") {
  using qsim::parse_qasm;
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg q[41];"), ContainsSubstring("statement 3") && ContainsSubstring("1..40"));
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg a[30];\nqreg b[11];"),
                    ContainsSubstring("statement 4") && ContainsSubstring("1..40"));
  // Would overflow int if the sizes were added first.
  CHECK_THROWS_WITH(parse_qasm(hdr + "qreg a[2];\nqreg b[2147483647];"), ContainsSubstring("1..40"));
  CHECK_NOTHROW(parse_qasm(hdr + "qreg a[30];\nqreg b[10];"));

  auto rz = [](const std::string& expr) { return parse_qasm(hdr + "qreg q[1];\nrz(" + expr + ") q[0];"); };
  CHECK_NOTHROW(rz(std::string(100, '(') + "1" + std::string(100, ')')));
  CHECK_THROWS_WITH(rz(std::string(100000, '(') + "1" + std::string(100000, ')')), ContainsSubstring("nested"));
  CHECK_THROWS_WITH(rz(std::string(100000, '-') + "1"), ContainsSubstring("nested"));
  std::string tower = "1";
  for (int i = 0; i < 100000; ++i) tower += "^1";
  CHECK_THROWS_WITH(rz(tower), ContainsSubstring("nested"));

  for (const char* bad : {"1/0", "-1/0", "0/0", "ln(0)", "sqrt(-1)", "exp(1000)", "10^10^10"}) {
    INFO(bad);
    CHECK_THROWS_WITH(rz(bad), ContainsSubstring("statement 4") && ContainsSubstring("finite"));
  }
  CHECK_NOTHROW(rz("1e-310"));  // below the smallest normal double
}
