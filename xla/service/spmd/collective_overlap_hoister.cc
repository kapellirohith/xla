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

#include "xla/service/spmd/collective_overlap_hoister.h"

#include <cstdint>
#include <memory>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/tsl/platform/status_macros.h"

namespace xla {
namespace {

bool IsHoistableCollective(const HloInstruction* instruction) {
  return instruction->opcode() == HloOpcode::kAllGather ||
         instruction->opcode() == HloOpcode::kReduceScatter;
}

bool IsComputeHeavy(const HloInstruction* instruction) {
  return instruction->opcode() == HloOpcode::kDot ||
         instruction->opcode() == HloOpcode::kConvolution;
}

}  // namespace

absl::StatusOr<bool> CollectiveOverlapHoister::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    std::vector<HloInstruction*> collectives;
    std::vector<HloInstruction*> compute_instructions;
    for (HloInstruction* instruction :
         computation->MakeInstructionPostOrder()) {
      if (IsHoistableCollective(instruction)) {
        collectives.push_back(instruction);
      } else if (IsComputeHeavy(instruction)) {
        compute_instructions.push_back(instruction);
      }
    }
    if (collectives.empty() || compute_instructions.empty()) {
      continue;
    }
    std::unique_ptr<HloReachabilityMap> reachability =
        HloReachabilityMap::Build(computation);
    absl::flat_hash_map<const HloInstruction*, int64_t> hoists_per_compute;
    for (HloInstruction* collective : collectives) {
      for (HloInstruction* compute : compute_instructions) {
        if (hoists_per_compute[compute] >= max_hoists_per_compute_) {
          continue;
        }
        // Only pair instructions with no dependency path in either direction
        // (data or control), so the added edge cannot create a cycle.
        if (reachability->IsReachable(collective, compute) ||
            reachability->IsReachable(compute, collective)) {
          continue;
        }
        RETURN_IF_ERROR(collective->AddControlDependencyTo(compute));
        ++hoists_per_compute[compute];
        changed = true;
        // The new edge changes reachability; recompute before considering
        // further pairs so that later insertions cannot form a cycle through
        // previously added edges.
        reachability = HloReachabilityMap::Build(computation);
        // Anchor each collective above at most one compute instruction.
        break;
      }
    }
  }
  return changed;
}

}  // namespace xla
