/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XLA_SERVICE_SPMD_COLLECTIVE_OVERLAP_HOISTER_H_
#define XLA_SERVICE_SPMD_COLLECTIVE_OVERLAP_HOISTER_H_

#include <cstdint>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {

// Opt-in pass that adds control dependencies from collective communication
// instructions (all-gather, reduce-scatter) to independent compute-heavy
// instructions (dot, convolution). Downstream schedulers must then start the
// collectives before the compute executes, so the network transfer can
// overlap with the compute (typically after async conversion splits the
// collectives into start/done pairs).
//
// Safety:
// - An edge is only added between a collective C and a compute instruction D
//   when neither can reach the other (through data or control edges), and
//   the reachability map is recomputed after every inserted edge, so the
//   pass can never create a dependency cycle.
// - The pass is deterministic over the module, so all SPMD participants make
//   identical decisions; the relative order of collectives is the same on
//   every rank and no cross-host deadlock can be introduced.
// - Each collective is anchored above at most one compute instruction, and
//   each compute instruction receives at most max_hoists_per_compute
//   collectives, bounding the constraints imposed on the scheduler.
//
// The pass is not wired into any default pipeline; running it is the opt-in.
class CollectiveOverlapHoister : public HloModulePass {
 public:
  explicit CollectiveOverlapHoister(int64_t max_hoists_per_compute = 2)
      : max_hoists_per_compute_(max_hoists_per_compute) {}

  absl::string_view name() const override {
    return "collective-overlap-hoister";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  int64_t max_hoists_per_compute_;
};

}  // namespace xla

#endif  // XLA_SERVICE_SPMD_COLLECTIVE_OVERLAP_HOISTER_H_
