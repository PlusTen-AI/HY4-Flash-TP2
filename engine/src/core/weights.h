// weights.h — tensor table (tools/tensor_table.py writes it) + this rank's slice of each tensor, read into host-visible
// memory. Placement rules (the table's `tp` column, TP = 2, rank r):
//   rep             both ranks hold the whole tensor
//   own:k           only rank k holds it (rank 1 gets 0 bytes)
//   d<k>            dim k halved: rank r keeps index range [r·n/2, (r+1)·n/2) of dim k (all other dims whole);
//                   col = d0, row = d1 (plain [out, in] weights). EXL3 trellis [in/16, out/16, 16K]: out split = d1,
//                   in split = d0; suh / svh d0 with them.
//   heads:G:<n><r|s>,…   dim0 = G groups (heads) × the fields' rows, group-major; each field kept for every group (r)
//                   or for this rank's half of the groups (s). Output field-major: field 0 of each kept group, then
//                   field 1 … (DSA kv_b: heads:32:192r,256s → W_UK [32·192] then this rank's W_UV [16·256])
//   rng:a,b,c       dim0 rows [a, b) on rank 0, [b, c) on rank 1 (Engram table: this rank's hash heads)
//   skip            not in the table for the loader
#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace hy4 {

struct TensorInfo {
  std::string file, dtype, tp, block, part;
  uint64_t offset = 0, nbytes = 0;
  std::vector<int64_t> shape;
};

class Weights {
 public:
  Weights(const std::string& model_dir, const std::string& table_tsv, int rank);
  ~Weights();
  bool has(const std::string& name) const { return t_.count(name) != 0; }
  const TensorInfo& info(const std::string& name) const;
  // This rank's local shape and byte count of `name` (no read).
  std::vector<int64_t> local_shape(const std::string& name) const;
  uint64_t local_bytes(const std::string& name) const;
  // First dim0 row of this rank's slice in the whole tensor (rng: a or b; 0 for every other rule).
  int64_t row_base(const std::string& name) const;
  // Read this rank's bytes of `name` (row-major, local_bytes() of them) into dst — any memory the CPU can write
  // (pageable, cudaMallocHost, managed). Thread-safe.
  void read(const std::string& name, void* dst) const;
  // The way to load many tensors: all slices at once on load_threads() threads, in pieces ≤ 8 MiB (small tensors in
  // parallel, big ones split). Returns the bytes read from the files (≥ the bytes kept: strided slices read their span).
  struct Job { std::string name; void* dst; };
  uint64_t read_many(const std::vector<Job>& jobs) const;
  // This rank's bytes of `name` (row-major). `shape` gets the local shape.
  std::vector<uint8_t> slice(const std::string& name, std::vector<int64_t>* shape = nullptr) const;
  // Whole tensor as stored (no split, no decode).
  std::vector<uint8_t> raw(const std::string& name) const;
  int rank() const { return rank_; }
  void drop_cache() const;  // posix_fadvise(DONTNEED) on every shard file (no root): GB10's driver wants free pages
  size_t count() const { return t_.size(); }
  std::vector<std::string> names() const;

  // One contiguous piece of a slice: `len` bytes at `src` (offset in the tensor) → `dst` (offset in the slice).
  struct Extent { uint64_t src, len, dst; };
  std::vector<Extent> extents(const std::string& name) const;

 private:
  std::string dir_;
  int rank_;
  std::unordered_map<std::string, TensorInfo> t_;
  std::unordered_map<std::string, int> fds_;
};

// Threads for loading (reads, host-side layout): the CPU's, at most 16. One stream reads NVMe at ~1.5 GB/s, 16 at ~5.
int load_threads();

size_t dtype_size(const std::string& dt);

}  // namespace hy4
