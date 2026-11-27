// Test binding for core/weights (tests/test_weights.py): the table's per-rank rules, a whole rank's load (every slice,
// the Engram table rows into their own allocation of a chosen memory kind), the loaded bytes back for comparison with
// direct safetensors reads, and the Engram memory-kind gather bench (weights_k.cu).
#include <torch/extension.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_map>

#include "core/weights.cc"  // (compiled in here: core/weights.cc and this file would both build weights.o)

void* wk_alloc(int kind, size_t bytes);
void wk_free(int kind, void* p);
void wk_prefetch(void* p, size_t bytes);
void wk_fill(int kind, void* p, size_t bytes);
std::vector<float> wk_bench(const void* tab, size_t bytes, const int64_t* rows, int n, int iters, uint16_t* out);
std::vector<int> wk_attrs();

namespace {
std::unique_ptr<hy4::Weights> g_w;
struct Loaded { uint8_t* p; uint64_t n; };
std::unordered_map<std::string, Loaded> g_at;
uint8_t* g_rest = nullptr;  // every non-Engram slice, back to back (pageable)
std::vector<void*> g_eng;   // Engram row slices, one allocation each
int g_kind = 1;

void free_all() {
  std::free(g_rest), g_rest = nullptr;
  for (void* p : g_eng) g_kind == 3 ? std::free(p) : wk_free(g_kind, p);
  g_eng.clear(), g_at.clear();
}
void w_open(const std::string& model_dir, const std::string& table, int rank) {
  free_all();
  g_w = std::make_unique<hy4::Weights>(model_dir, table, rank);
}
void w_close() { free_all(), g_w.reset(); }
std::vector<std::string> names() { return g_w->names(); }
// tp, block, local shape, local bytes, row base
std::tuple<std::string, std::string, std::vector<int64_t>, int64_t, int64_t> rule(const std::string& n) {
  const auto& ti = g_w->info(n);
  return {ti.tp, ti.block, g_w->local_shape(n), int64_t(g_w->local_bytes(n)), g_w->row_base(n)};
}
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Load this rank's slices: the rest into one pageable buffer, the Engram rows (block engram_rows) into memory of
// `kind` (1 cudaMallocHost · 2 managed, prefetched to the GPU after the read · 3 pageable). → {rest bytes kept, rest
// bytes read, rest s, engram bytes, engram read, engram s, prefetch s}
std::vector<double> load(int kind) {
  free_all();
  g_kind = kind;
  std::vector<hy4::Weights::Job> rest, eng;
  uint64_t nr = 0;
  for (auto& n : g_w->names()) if (g_w->info(n).block != "engram_rows") nr += g_w->local_bytes(n);
  g_rest = static_cast<uint8_t*>(std::malloc(nr));
  uint64_t o = 0, ne = 0;
  for (auto& n : g_w->names()) {
    const uint64_t b = g_w->local_bytes(n);
    if (g_w->info(n).block == "engram_rows") {
      void* p = kind == 3 ? std::malloc(b) : wk_alloc(kind, b);
      if (!p) throw std::runtime_error("engram alloc failed");
      g_eng.push_back(p), ne += b;
      g_at[n] = {static_cast<uint8_t*>(p), b};
      eng.push_back({n, p});
    } else {
      g_at[n] = {g_rest + o, b};
      if (b) rest.push_back({n, g_rest + o});
      o += b;
    }
  }
  double t0 = now();
  const uint64_t rr = g_w->read_many(rest);
  double t1 = now();
  const uint64_t er = g_w->read_many(eng);
  double t2 = now();
  if (kind == 2) for (auto& j : eng) wk_prefetch(j.dst, g_w->local_bytes(j.name));
  double t3 = now();
  g_w->drop_cache();
  return {double(nr), double(rr), t1 - t0, double(ne), double(er), t2 - t1, t3 - t2};
}
// the loaded bytes of `name` (rows [r0, r1) of dim0 when r1 > r0: Engram slices)
torch::Tensor get(const std::string& n, int64_t r0, int64_t r1) {
  const auto& L = g_at.at(n);
  uint64_t a = 0, len = L.n;
  if (r1 > r0) {
    const uint64_t rb = L.n / g_w->local_shape(n)[0];
    a = r0 * rb, len = (r1 - r0) * rb;
  }
  auto t = torch::empty({int64_t(len)}, torch::kUInt8);
  std::memcpy(t.data_ptr(), L.p + a, len);
  return t;
}

// Engram memory kinds: gather n random rows (98 B) from a `gib` GiB buffer of `kind`; → {gather ms (median), read ms}
std::vector<double> bench_kind(int kind, double gib, torch::Tensor rows) {  // rows [iters, n]
  const size_t bytes = size_t(gib * double(1ull << 30)) / 98 * 98;
  void* p = wk_alloc(kind, bytes);
  if (!p) return {-1, -1};
  wk_fill(kind, p, bytes);
  if (kind == 2) wk_prefetch(p, bytes);
  auto out = torch::empty({rows.size(1) * 49}, rows.options().dtype(torch::kInt16));
  auto r = wk_bench(p, bytes, rows.data_ptr<int64_t>(), int(rows.size(1)), int(rows.size(0)),
                    reinterpret_cast<uint16_t*>(out.data_ptr()));
  wk_free(kind, p);
  return {r[0], r[1]};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("open", &w_open);
  m.def("close", &w_close);
  m.def("names", &names);
  m.def("rule", &rule);
  m.def("load", &load);
  m.def("get", &get, py::arg("name"), py::arg("r0") = 0, py::arg("r1") = 0);
  m.def("free", &free_all);
  m.def("bench_kind", &bench_kind);
  m.def("attrs", &wk_attrs);
  m.def("threads", &hy4::load_threads);
}
