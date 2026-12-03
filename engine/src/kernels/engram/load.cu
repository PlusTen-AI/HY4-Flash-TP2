// load.cu — Engram table rows of one rank (engram.h engram_table_load): only this rank's heads' rows are read from
// ngram_embedding.safetensors (heads are contiguous: rank r = buckets [off[8r], off[8r+7] + prime[8r+7])), with
// O_DIRECT (no page cache) in 64 MiB pieces on 8 threads; if the file system refuses O_DIRECT, buffered pread with
// POSIX_FADV_DONTNEED after each piece. Mode 0 reads straight into pinned host memory mapped for the GPU (vLLM's
// cpu_offload form); mode 1 into pinned staging pieces copied to cudaMalloc memory; mode 2 the same into
// cudaMallocManaged memory (preferred location + accessed by this GPU: the engine's form — random row gathers from
// large cudaMalloc buffers hit GB10's address-translation cliff). On a node without the checkpoint (cluster.weights_on)
// the same bytes come over the link from the node with it (core/weights.h weights_read), in the same pieces.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "kernels/engram/engram.h"

namespace hy4 {
namespace {

struct Ent {
  std::string dtype;
  uint64_t a = 0, b = 0;
};
// one tensor entry of a safetensors JSON header (names here are unique and never a prefix of another quoted name)
Ent find(const std::string& hdr, const std::string& name) {
  const size_t p = hdr.find("\"" + name + "\"");
  if (p == std::string::npos) qlog::fail("engram", "no tensor %s", name.c_str());
  const size_t e = hdr.find('}', p);
  const std::string obj = hdr.substr(p, e - p);
  Ent t;
  size_t d = obj.find("\"dtype\"");
  d = obj.find('"', obj.find(':', d) + 1);
  t.dtype = obj.substr(d + 1, obj.find('"', d + 1) - d - 1);
  const size_t o = obj.find('[', obj.find("\"data_offsets\""));
  if (std::sscanf(obj.c_str() + o, "[%llu,%llu]", (unsigned long long*)&t.a, (unsigned long long*)&t.b) != 2 &&
      std::sscanf(obj.c_str() + o, "[ %llu , %llu ]", (unsigned long long*)&t.a, (unsigned long long*)&t.b) != 2)
    qlog::fail("engram", "bad header entry %s", name.c_str());
  return t;
}

void pread_full(int fd, void* dst, size_t n, uint64_t off, const std::string& f) {
  for (size_t done = 0; done < n;) {
    const ssize_t r = pread(fd, (char*)dst + done, n - done, off + done);
    if (r <= 0) qlog::fail("engram", "read failed: %s @%llu", f.c_str(), (unsigned long long)(off + done));
    done += size_t(r);
  }
}

}  // namespace

EngramTable engram_table_load(const std::string& file, int layer, int rank, int mode) {
  if (!is_engram(layer) || (rank != 0 && rank != 1) || (mode < 0 || mode > 2))
    qlog::fail("engram", "table load: layer %d rank %d mode %d", layer, rank, mode);
  EngramTable t;
  t.mode = mode;
  const bool link = weights_from_link();  // the file is on the other node: its bytes over the link
  const int fd = link ? -1 : open(file.c_str(), O_RDONLY);
  if (!link && fd < 0) qlog::fail("engram", "cannot open %s", file.c_str());
  auto rd = [&](void* dst, size_t n, uint64_t off) {
    if (link) weights_read(file, dst, n, off);
    else pread_full(fd, dst, n, off, file);
  };
  uint64_t hlen = 0;
  rd(&hlen, 8, 0);
  std::string hdr(hlen, '\0');
  rd(hdr.data(), hlen, 8);
  const uint64_t data0 = 8 + hlen;
  const std::string p = "model.layers." + std::to_string(layer) + ".engram_layer.multi_head_embedding.embedding.";
  auto small = [&](const char* leaf, const char* dt, void* dst, size_t n) {
    const Ent e = find(hdr, p + leaf);
    if (e.dtype != dt || e.b - e.a != n) qlog::fail("engram", "%s%s: %s %llu B", p.c_str(), leaf, e.dtype.c_str(),
                                                   (unsigned long long)(e.b - e.a));
    rd(dst, n, data0 + e.a);
  };
  uint16_t hb[16 * 96];
  small("layer_multipliers", "I64", t.mult, sizeof t.mult);
  small("head_vocab_sizes", "I64", t.prime, sizeof t.prime);
  small("head_offsets", "I64", t.off, sizeof t.off);
  small("head_bias", "F16", hb, sizeof hb);
  const Ent tr = find(hdr, p + "trellis");
  const uint64_t nrows = (tr.b - tr.a) / (kEngramWords * 2);
  if (tr.dtype != "I16" || nrows * kEngramWords * 2 != tr.b - tr.a || t.off[15] + t.prime[15] != int64_t(nrows))
    qlog::fail("engram", "layer %d trellis: %llu rows, heads end at %lld", layer, (unsigned long long)nrows,
               (long long)(t.off[15] + t.prime[15]));
  t.row0 = t.off[8 * rank];
  t.row1 = t.off[8 * rank + 7] + t.prime[8 * rank + 7];
  CUDA_CHECK(cudaMalloc(&t.head_bias, sizeof hb));
  CUDA_CHECK(cudaMemcpy(t.head_bias, hb, sizeof hb, cudaMemcpyHostToDevice));

  // byte span [base, base + len), widened to 4 KiB for O_DIRECT; the rows start (base − a0) into the buffer
  constexpr uint64_t kAl = 4096, kPiece = uint64_t(64) << 20;
  const uint64_t base = data0 + tr.a + uint64_t(t.row0) * kEngramWords * 2;
  const uint64_t len = uint64_t(t.row1 - t.row0) * kEngramWords * 2;
  const uint64_t a0 = base & ~(kAl - 1), a1 = (base + len + kAl - 1) & ~(kAl - 1), span = a1 - a0;
  uint8_t* host = nullptr;
  uint8_t* dev = nullptr;
  if (mode == 0) {
    CUDA_CHECK(cudaHostAlloc(&host, span, cudaHostAllocMapped | cudaHostAllocPortable));
    t.alloc = host;
  } else if (mode == 1) {
    CUDA_CHECK(cudaMalloc(&dev, span));
    t.alloc = dev;
  } else {
    int d = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaMallocManaged(&dev, span));
    cudaMemLocation loc{};
    loc.type = cudaMemLocationTypeDevice, loc.id = d;
    CUDA_CHECK(cudaMemAdvise(dev, span, cudaMemAdviseSetPreferredLocation, loc));
    CUDA_CHECK(cudaMemAdvise(dev, span, cudaMemAdviseSetAccessedBy, loc));
    t.alloc = dev;
  }
  int dfd = link ? -1 : open(file.c_str(), O_RDONLY | O_DIRECT);
  t.direct = dfd >= 0;
  const int nth = 8;
  const uint64_t npieces = (span + kPiece - 1) / kPiece;
  std::atomic<uint64_t> next{0};
  std::atomic<bool> refused{false};
  const auto t0 = std::chrono::steady_clock::now();
  auto worker = [&](bool direct) {
    const int rfd = direct ? dfd : fd;
    uint8_t* stage = nullptr;
    if (mode != 0) CUDA_CHECK(cudaHostAlloc(&stage, kPiece, cudaHostAllocDefault));
    for (uint64_t i; (i = next.fetch_add(1)) < npieces;) {
      const uint64_t off = a0 + i * kPiece, n = std::min(kPiece, a1 - off);
      uint8_t* dst = mode == 0 ? host + (off - a0) : stage;
      if (link) {  // the rows' bytes (the alignment pad past them zero, as past the end of the file below)
        const uint64_t m = std::min(n, base + len - off);
        weights_read(file, dst, m, off);
        std::memset(dst + m, 0, n - m);
      }
      for (uint64_t done = link ? n : 0; done < n;) {
        const ssize_t r = pread(rfd, dst + done, n - done, off + done);
        if (r < 0 && direct) {
          refused = true;
          break;
        }
        if (r < 0) qlog::fail("engram", "read failed: %s @%llu", file.c_str(), (unsigned long long)(off + done));
        if (r == 0) {  // end of file inside the last aligned piece
          std::memset(dst + done, 0, n - done);
          break;
        }
        done += uint64_t(r);
      }
      if (refused) break;
      if (!direct && !link) posix_fadvise(fd, off, n, POSIX_FADV_DONTNEED);
      if (mode != 0) CUDA_CHECK(cudaMemcpy(dev + (off - a0), stage, n, cudaMemcpyHostToDevice));
    }
    if (stage) cudaFreeHost(stage);
  };
  auto run = [&](bool direct) {
    std::vector<std::thread> th;
    for (int i = 0; i < nth; i++) th.emplace_back(worker, direct);
    for (auto& x : th) x.join();
  };
  if (t.direct) {
    run(true);
    if (refused) {  // O_DIRECT not supported here: start over buffered
      t.direct = false;
      next = 0;
      run(false);
    }
  } else {
    run(false);
  }
  t.load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (dfd >= 0) close(dfd);
  if (fd >= 0) close(fd);
  if (mode == 0) {
    uint8_t* d = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&d, host, 0));
    t.rows = reinterpret_cast<const uint16_t*>(d + (base - a0));
  } else {
    t.rows = reinterpret_cast<const uint16_t*>(dev + (base - a0));
  }
  return t;
}

void engram_table_free(EngramTable& t) {
  if (t.alloc) {
    if (t.mode == 0) cudaFreeHost(t.alloc);
    else cudaFree(t.alloc);
  }
  if (t.head_bias) cudaFree(t.head_bias);
  t = EngramTable{};
}

}  // namespace hy4
