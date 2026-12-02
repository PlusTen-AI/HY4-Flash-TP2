#include "core/weights.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>

#include "core/log.h"

namespace PLUS_NS {

static std::vector<std::string> split(const std::string& s, char d) {
  std::vector<std::string> r;
  std::string x;
  std::istringstream is(s);
  while (std::getline(is, x, d)) r.push_back(x);
  if (!s.empty() && s.back() == d) r.emplace_back();
  return r;
}

size_t dtype_size(const std::string& dt) {
  if (dt == "BF16" || dt == "F16" || dt == "I16") return 2;
  if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
  if (dt == "F64" || dt == "I64" || dt == "U64") return 8;
  return 1;  // U8, I8, F8_E4M3, BOOL
}

Weights::Weights(const std::string& model_dir, const std::string& table_tsv, int rank, int world)
    : dir_(model_dir), rank_(rank), world_(world) {
  if (world < 1 || rank < 0 || rank >= world) qlog::fail("weights", "rank %d of world %d", rank, world);
  std::ifstream f(table_tsv);
  if (!f) qlog::fail("weights", "no tensor table: %s", table_tsv.c_str());
  std::string line;
  std::getline(f, line);
  auto hdr = split(line, '\t');
  auto col = [&](const char* n) {
    for (size_t i = 0; i < hdr.size(); i++) if (hdr[i] == n) return int(i);
    qlog::fail("weights", "tensor table has no %s column", n);
  };
  int c_name = col("name"), c_file = col("file"), c_off = col("offset"), c_nb = col("nbytes"), c_dt = col("dtype"),
      c_sh = col("shape"), c_tp = col("tp"), c_bl = col("block"), c_pa = col("part");
  while (std::getline(f, line)) {
    auto v = split(line, '\t');
    if (v[c_tp] == "skip") continue;
    TensorInfo ti{v[c_file], v[c_dt], v[c_tp], v[c_bl], v[c_pa], std::stoull(v[c_off]), std::stoull(v[c_nb]), {}};
    if (v[c_sh] != "-") for (auto& d : split(v[c_sh], 'x')) ti.shape.push_back(std::stoll(d));
    if (ti.tp == "-") qlog::fail("weights", "tp column is empty — rebuild the table with tools/tensor_table.py");
    t_.emplace(v[c_name], std::move(ti));
  }
  for (auto& [n, ti] : t_) {
    if (fds_.count(ti.file)) continue;
    int fd = open((dir_ + "/" + ti.file).c_str(), O_RDONLY);
    if (fd < 0) qlog::fail("weights", "cannot open: %s", ti.file.c_str());
    fds_[ti.file] = fd;
  }
  drop_cache();  // start from an empty page cache for the shard files (left by earlier readers)
}

int load_threads() { return std::max(1, std::min<int>(16, std::thread::hardware_concurrency())); }

void Weights::drop_cache() const {
  for (auto& [f, fd] : fds_) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
}

Weights::~Weights() {
  for (auto& [k, fd] : fds_) close(fd);
}

const TensorInfo& Weights::info(const std::string& name) const {
  auto it = t_.find(name);
  if (it == t_.end()) qlog::fail("weights", "no such tensor: %s", name.c_str());
  return it->second;
}

std::vector<std::string> Weights::names() const {
  std::vector<std::string> v;
  v.reserve(t_.size());
  for (auto& [n, _] : t_) v.push_back(n);
  std::sort(v.begin(), v.end());
  return v;
}

namespace {
struct Field { int64_t rows; bool all; };
// heads:G:<n><r|s>,… → G and the fields
int64_t parse_heads(const std::string& name, const std::string& tp, std::vector<Field>* fl) {
  auto p = split(tp, ':');
  if (p.size() != 3) qlog::fail("weights", "%s: bad rule %s", name.c_str(), tp.c_str());
  for (auto& s : split(p[2], ',')) {
    if (s.size() < 2 || (s.back() != 'r' && s.back() != 's')) qlog::fail("weights", "%s: bad field %s", name.c_str(), s.c_str());
    fl->push_back({std::stoll(s.substr(0, s.size() - 1)), s.back() == 'r'});
  }
  return std::stoll(p[1]);
}
std::vector<int64_t> parse_rng(const std::string& name, const std::string& tp, int world) {  // world + 1 bounds
  std::vector<int64_t> b;
  for (auto& s : split(tp.substr(4), ',')) b.push_back(std::stoll(s));
  bool ok = b.size() == size_t(world) + 1;
  for (size_t i = 1; ok && i < b.size(); i++) ok = b[i - 1] <= b[i];
  if (!ok) qlog::fail("weights", "%s: bad rule %s (world %d)", name.c_str(), tp.c_str(), world);
  return b;
}
int split_dim(const std::string& tp) {  // d<k> / col / row → k, else −1
  if (tp == "col") return 0;
  if (tp == "row") return 1;
  if (tp.size() >= 2 && tp[0] == 'd' && std::isdigit(static_cast<unsigned char>(tp[1]))) return std::stoi(tp.substr(1));
  return -1;
}
}  // namespace

std::vector<Weights::Extent> Weights::extents(const std::string& name) const {
  const auto& ti = info(name);
  const std::string& tp = ti.tp;
  const int r = rank_, W = world_;
  const uint64_t isz = dtype_size(ti.dtype);
  std::vector<Extent> e;
  if (tp == "rep") {
    e.push_back({0, ti.nbytes, 0});
  } else if (tp.rfind("own:", 0) == 0) {
    if (std::stoi(tp.substr(4)) == r) e.push_back({0, ti.nbytes, 0});
  } else if (int k = split_dim(tp); k >= 0) {
    if (k >= int(ti.shape.size()) || ti.shape[k] % W)
      qlog::fail("weights", "%s: %s on shape of rank %zu", name.c_str(), tp.c_str(), ti.shape.size());
    uint64_t outer = 1, inner = isz;
    for (int i = 0; i < k; i++) outer *= ti.shape[i];
    for (size_t i = k + 1; i < ti.shape.size(); i++) inner *= ti.shape[i];
    const uint64_t dk = ti.shape[k], h = dk / W * inner;
    for (uint64_t o = 0; o < outer; o++) e.push_back({o * dk * inner + r * h, h, o * h});
  } else if (tp.rfind("heads:", 0) == 0) {
    std::vector<Field> fl;
    const int64_t G = parse_heads(name, tp, &fl);
    int64_t per = 0;
    for (auto& f : fl) per += f.rows;
    if (ti.shape.size() != 2 || G * per != ti.shape[0] || G % W)
      qlog::fail("weights", "%s: %s does not fit dim0 %lld", name.c_str(), tp.c_str(), (long long)ti.shape[0]);
    const uint64_t rb = ti.nbytes / ti.shape[0];
    uint64_t dst = 0;
    int64_t foff = 0;
    for (auto& f : fl) {
      const int64_t g0 = f.all ? 0 : r * G / W, g1 = f.all ? G : (r + 1) * G / W;
      for (int64_t g = g0; g < g1; g++, dst += f.rows * rb) e.push_back({uint64_t(g * per + foff) * rb, f.rows * rb, dst});
      foff += f.rows;
    }
  } else if (tp.rfind("rng:", 0) == 0) {
    auto b = parse_rng(name, tp, W);
    if (ti.shape.empty() || b[W] != ti.shape[0]) qlog::fail("weights", "%s: %s ≠ dim0", name.c_str(), tp.c_str());
    const uint64_t rb = ti.nbytes / ti.shape[0];
    e.push_back({uint64_t(b[r]) * rb, uint64_t(b[r + 1] - b[r]) * rb, 0});
  } else {
    qlog::fail("weights", "%s: unknown tp rule %s", name.c_str(), tp.c_str());
  }
  return e;
}

std::vector<int64_t> Weights::local_shape(const std::string& name) const {
  const auto& ti = info(name);
  std::vector<int64_t> s = ti.shape;
  const std::string& tp = ti.tp;
  if (tp.rfind("own:", 0) == 0) {
    if (std::stoi(tp.substr(4)) != rank_) s.assign(1, 0);
  } else if (int k = split_dim(tp); k >= 0) {
    s[k] /= world_;
  } else if (tp.rfind("heads:", 0) == 0) {
    std::vector<Field> fl;
    const int64_t G = parse_heads(name, tp, &fl);
    int64_t rows = 0;
    for (auto& f : fl) rows += f.rows * (f.all ? G : G / world_);
    s[0] = rows;
  } else if (tp.rfind("rng:", 0) == 0) {
    auto b = parse_rng(name, tp, world_);
    s[0] = b[rank_ + 1] - b[rank_];
  }
  return s;
}

uint64_t Weights::local_bytes(const std::string& name) const {
  uint64_t n = 0;
  for (auto& x : extents(name)) n += x.len;
  return n;
}

int64_t Weights::row_base(const std::string& name) const {
  const auto& ti = info(name);
  return ti.tp.rfind("rng:", 0) == 0 ? parse_rng(name, ti.tp, world_)[rank_] : 0;
}

// ---- reading ------------------------------------------------------------------------------------------------------
// A unit is one pread of a file span: straight into the destination (`direct`), or into a thread-local buffer and
// then scattered (several small extents of a strided slice whose gaps are small: one read instead of many tiny ones).
namespace {
constexpr uint64_t kPiece = uint64_t(8) << 20;  // largest single pread
constexpr uint64_t kSmall = uint64_t(1) << 20;  // extents below this are grouped into spans
constexpr uint64_t kGap = uint64_t(64) << 10;   // largest hole read through inside a span (readahead reads it anyway)
struct Unit {
  int fd;
  uint64_t off, len;  // absolute file span
  uint8_t* direct;    // destination of the whole span, or null
  uint8_t* base;      // slice destination (scatter)
  std::vector<Weights::Extent> ex;  // scatter: src relative to the span start, dst relative to base
};
void pread_full(int fd, uint8_t* dst, uint64_t len, uint64_t off, const std::string& file) {
  for (uint64_t done = 0; done < len;) {
    ssize_t r = pread(fd, dst + done, len - done, off + done);
    if (r <= 0) qlog::fail("weights", "read failed: %s @%llu", file.c_str(), (unsigned long long)(off + done));
    done += r;
  }
}
}  // namespace

uint64_t Weights::read_many(const std::vector<Job>& jobs) const {
  std::vector<Unit> units;
  std::vector<const std::string*> ufile;
  for (auto& j : jobs) {
    const auto& ti = info(j.name);
    const int fd = fds_.at(ti.file);
    auto ex = extents(j.name);
    std::sort(ex.begin(), ex.end(), [](auto& a, auto& b) { return a.src < b.src; });
    uint8_t* dst = static_cast<uint8_t*>(j.dst);
    for (size_t i = 0; i < ex.size();) {
      if (ex[i].len >= kSmall) {  // big extent: direct pieces
        for (uint64_t a = 0; a < ex[i].len; a += kPiece) {
          const uint64_t n = std::min(kPiece, ex[i].len - a);
          units.push_back({fd, ti.offset + ex[i].src + a, n, dst + ex[i].dst + a, nullptr, {}});
          ufile.push_back(&ti.file);
        }
        i++;
        continue;
      }
      size_t k = i + 1;  // group small extents while the span stays ≤ kPiece and the holes small
      while (k < ex.size() && ex[k].len < kSmall && ex[k].src >= ex[k - 1].src + ex[k - 1].len &&
             ex[k].src - (ex[k - 1].src + ex[k - 1].len) <= kGap && ex[k].src + ex[k].len - ex[i].src <= kPiece)
        k++;
      const uint64_t s0 = ex[i].src, s1 = ex[k - 1].src + ex[k - 1].len;
      if (k == i + 1) {
        units.push_back({fd, ti.offset + s0, s1 - s0, dst + ex[i].dst, nullptr, {}});
      } else {
        Unit u{fd, ti.offset + s0, s1 - s0, nullptr, dst, {}};
        for (size_t m = i; m < k; m++) u.ex.push_back({ex[m].src - s0, ex[m].len, ex[m].dst});
        units.push_back(std::move(u));
      }
      ufile.push_back(&ti.file);
      i = k;
    }
  }
  std::atomic<size_t> next{0};
  std::atomic<uint64_t> bytes{0};
  auto work = [&] {
    std::vector<uint8_t> buf;
    for (size_t i; (i = next.fetch_add(1)) < units.size();) {
      const Unit& u = units[i];
      if (u.direct) {
        pread_full(u.fd, u.direct, u.len, u.off, *ufile[i]);
      } else {
        buf.resize(u.len);
        pread_full(u.fd, buf.data(), u.len, u.off, *ufile[i]);
        for (auto& x : u.ex) std::memcpy(u.base + x.dst, buf.data() + x.src, x.len);
      }
      // drop what was just read from the page cache (no root needed): on GB10 the GPU driver allocates from free
      // pages, and tens of GB of cached shard pages can stall cudaMalloc
      posix_fadvise(u.fd, u.off, u.len, POSIX_FADV_DONTNEED);
      bytes += u.len;
    }
  };
  const int nt = int(std::min<size_t>(load_threads(), units.size()));
  if (nt < 2) {
    work();
  } else {
    std::vector<std::thread> th;
    for (int i = 0; i < nt; i++) th.emplace_back(work);
    for (auto& x : th) x.join();
  }
  return bytes;
}

void Weights::read(const std::string& name, void* dst) const { read_many({{name, dst}}); }

std::vector<uint8_t> Weights::raw(const std::string& name) const {
  const auto& ti = info(name);
  std::vector<uint8_t> b(ti.nbytes);
  const int fd = fds_.at(ti.file);
  pread_full(fd, b.data(), ti.nbytes, ti.offset, ti.file);
  posix_fadvise(fd, ti.offset, ti.nbytes, POSIX_FADV_DONTNEED);
  return b;
}

std::vector<uint8_t> Weights::slice(const std::string& name, std::vector<int64_t>* shape_out) const {
  std::vector<uint8_t> out(local_bytes(name));
  if (!out.empty()) read(name, out.data());
  if (shape_out) *shape_out = local_shape(name);
  return out;
}

}  // namespace PLUS_NS
