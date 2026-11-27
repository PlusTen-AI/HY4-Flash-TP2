// patches.h — runtime switches for the numbered patches listed in patches.def.
//   if (hy4::patch::on(hy4::patch::rdma_ar)) { … }
#pragma once
#include <string>

namespace hy4::patch {

enum Id : int {
#define HY4_PATCH(num, name, def, what) name = num,
#include "model/patches.def"
#undef HY4_PATCH
  kNone = 0
};

bool on(Id id);           // patches.def default, overridden once by env HY4_PATCHES ("+name,-name")
std::string active();     // "P001 rdma_ar, …" or "none" — logged once at engine start
void set(Id id, bool on); // tests: switch a patch inside one process (base vs patch comparisons)
void set(const std::string& name, bool on);
bool on(const std::string& name);  // by name (bindings); unknown name → fail

}  // namespace hy4::patch
