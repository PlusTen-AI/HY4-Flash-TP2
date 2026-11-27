// dfly_bf16.cc — P590 draft_bf16: the DFly2 drafter's 44 linears (per layer q_a, kv_a, q_b, linear_gate, o_proj,
// mlp gate / up / down; mtp_fusion.eh_proj, hidden_correction gate / up / down) as exact bf16 GEMMs (kernels/linear:
// bf16 × bf16, fp32 accumulate, bf16 out — vLLM's) from the original checkpoint's BF16 tensors (tencent/Hy4-flash
// @1e3e400 model-00148-of-00148.safetensors; HY4_DFLY_BF16, default ../Hy4-flash-DFly2-BF16/ next to the model)
// instead of the EXL3 conversion's 4-bit copies (mtp_bits 4). The EXL3 matrices stay loaded; while a drafting runs,
// dfly.cc sets this file's hook in exl3_linear, which answers the calls of every matrix with a twin (dfly.cc then takes
// its base path: no side streams, pairs, hidden-half groups or prefetches — they read the trellis directly). Norms,
// sinks, kv_b, the fusion gate and the confidence head stay the EXL3 file's (BF16 there too, or BF16 → F32 / F16).
// The head stays as configured (P254 or the target's). Verification is the target's: the output is unchanged.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "kernels/exl3/exl3.h"
#include "kernels/linear/linear.h"

namespace hy4 {
namespace {
std::unordered_map<const Exl3Mat*, Lin> g_twin;
size_t g_bytes = 0;

bool twin_hook(const Exl3Mat& w, const bf16* x, int M, int ldx, bf16* y, cudaStream_t s) {
  const auto it = g_twin.find(&w);
  if (it == g_twin.end()) return false;
  const Lin& L = it->second;
  if (ldx != L.k) qlog::fail("dfly", "bf16 twin: ldx %d, k %d", ldx, L.k);
  lin_forward(L, x, y, M, s);
  return true;
}

// dtype, shape ("AxB"), absolute offset and bytes of one tensor of a safetensors header
bool st_find(const std::string& hdr, uint64_t base, const std::string& name, std::string& dt, std::string& shape,
             uint64_t& off, uint64_t& len) {
  const size_t k = hdr.find("\"" + name + "\"");
  if (k == std::string::npos) return false;
  const std::string o = hdr.substr(k, hdr.find('}', k) - k);
  size_t a = o.find("\"dtype\"");
  a = o.find('"', o.find(':', a) + 1);
  dt = o.substr(a + 1, o.find('"', a + 1) - a - 1);
  a = o.find('[', o.find("\"shape\""));
  shape.clear();
  for (char c : o.substr(a + 1, o.find(']', a) - a - 1))
    if (c != ' ') shape += c == ',' ? 'x' : c;
  a = o.find('[', o.find("\"data_offsets\""));
  unsigned long long b0 = 0, b1 = 0;
  if (std::sscanf(o.c_str() + a, "[%llu , %llu]", &b0, &b1) != 2 &&
      std::sscanf(o.c_str() + a, "[%llu,%llu]", &b0, &b1) != 2)
    return false;
  off = base + b0, len = b1 - b0;
  return true;
}
}  // namespace

// mats: each EXL3 matrix with its tensor name under model.dfly_layers. (no ".weight"); loaded once. The split of each
// is read from the shapes: [out, in] = this rank's → rep, [2·out, in] → d0 (output features), [out, 2·in] → d1.
void dfly_bf16_load(const std::vector<std::pair<const Exl3Mat*, std::string>>& mats, const std::string& model_dir,
                    int rank) {
  if (!g_twin.empty()) return;
  const char* e = std::getenv("HY4_DFLY_BF16");
  const std::string path = e && *e ? std::string(e)
                                   : model_dir + "/../Hy4-flash-DFly2-BF16/model-00148-of-00148.safetensors";
  std::ifstream f(path, std::ios::binary);
  if (!f) qlog::fail("dfly", "bf16 drafter: cannot open %s (HY4_DFLY_BF16)", path.c_str());
  uint64_t n = 0;
  f.read(reinterpret_cast<char*>(&n), 8);
  if (!f || n > (64u << 20)) qlog::fail("dfly", "bf16 drafter: bad header in %s", path.c_str());
  std::string hdr(n, '\0');
  f.read(hdr.data(), std::streamsize(n));
  const size_t sl = path.rfind('/');
  const std::string dir = sl == std::string::npos ? "." : path.substr(0, sl), file = path.substr(sl + 1);
  const std::string tsv = "/tmp/hy4-dbf16-" + std::to_string(rank) + "-" + std::to_string(getpid()) + ".tsv";
  {
    std::ofstream t(tsv);
    t << "name\tfile\toffset\tnbytes\tdtype\tshape\tlayer\tblock\tpart\ttp\tlin\n";
    for (const auto& [m, nm] : mats) {
      const std::string full = "model.dfly_layers." + nm + ".weight";
      std::string dt, sh;
      uint64_t off = 0, len = 0;
      if (!st_find(hdr, 8 + n, full, dt, sh, off, len)) qlog::fail("dfly", "bf16 drafter: no %s", full.c_str());
      long long r = 0, c = 0;
      if (dt != "BF16" || std::sscanf(sh.c_str(), "%lldx%lld", &r, &c) != 2)
        qlog::fail("dfly", "bf16 drafter: %s is %s %s", full.c_str(), dt.c_str(), sh.c_str());
      // (kv_a: 576 rows, EXL3 padded to 640 — the twin gets zero rows; only the first 576 columns are read)
      const char* tp = r <= m->out && r > m->out - 128 && c == m->in ? "rep" : r == 2LL * m->out && c == m->in ? "d0"
                       : r == m->out && c == 2LL * m->in ? "d1" : nullptr;
      if (!tp) qlog::fail("dfly", "bf16 drafter: %s %s vs EXL3 %d × %d a rank", full.c_str(), sh.c_str(), m->out, m->in);
      t << full << '\t' << file << '\t' << off << '\t' << len << '\t' << dt << '\t' << sh << "\tdfly\tdfly_bf16\t" << nm
        << '\t' << tp << "\t-\n";
    }
  }
  Weights W(dir, tsv, rank);
  std::remove(tsv.c_str());
  for (const auto& [m, nm] : mats) {
    const std::string full = "model.dfly_layers." + nm + ".weight";
    std::vector<int64_t> sh;
    std::vector<uint8_t> wb = W.slice(full, &sh);
    wb.resize(size_t(m->out) * m->in * 2, 0);  // (zero rows up to the EXL3 width)
    Lin L = lin_make(WMat::BF16, m->out, int(sh.at(1)), wb.data(), nullptr);
    if (L.n != m->out || L.k != m->in) qlog::fail("dfly", "bf16 drafter: %s %d × %d", nm.c_str(), L.n, L.k);
    g_bytes += size_t(L.n) * L.k * 2;
    g_twin.emplace(m, L);
  }
  W.drop_cache();
  qlog::ok("dfly", "rank%d · P590 bf16 drafter: %zu linears, %.2f GB a rank (%s)", rank, g_twin.size(), g_bytes / 1e9,
           file.c_str());
}

// the hook around one drafting (dfly.cc)
void dfly_bf16_scope(bool on) { exl3_set_hook(on ? twin_hook : nullptr); }

}  // namespace hy4
