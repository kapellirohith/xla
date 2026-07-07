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

#include <cstddef>
#include <memory>

#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/tsl/platform/statusor.h"

namespace xla {
namespace {

class CollectiveOverlapHoisterTest : public HloHardwareIndependentTestBase {
 protected:
  bool HasControlPredecessor(const HloInstruction* instruction,
                             const HloInstruction* predecessor) {
    return absl::c_linear_search(instruction->control_predecessors(),
                                 predecessor);
  }
};

TEST_F(CollectiveOverlapHoisterTest, HoistsIndependentAllGatherAboveDot) {
  constexpr absl::string_view hlo_string = R"(
HloModule m

ENTRY e {
  p0 = f32[8,16] parameter(0)
  p1 = f32[16,16] parameter(1)
  p2 = f32[8,16] parameter(2)
  ag = f32[8,16] all-gather(p2), dimensions={0}, replica_groups={{0}}
  d = f32[8,16] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT t = (f32[8,16], f32[8,16]) tuple(d, ag)
})";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  CollectiveOverlapHoister hoister;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&hoister, module.get()));
  EXPECT_TRUE(changed);

  const HloInstruction* dot = FindInstruction(module.get(), "d");
  const HloInstruction* all_gather = FindInstruction(module.get(), "ag");
  EXPECT_TRUE(HasControlPredecessor(dot, all_gather));
}

TEST_F(CollectiveOverlapHoisterTest,
       HoistsIndependentReduceScatterAboveConvolution) {
  constexpr absl::string_view hlo_string = R"(
HloModule m

sum {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT s = f32[] add(a, b)
}

ENTRY e {
  p0 = f32[8,16] parameter(0)
  a0 = f32[1,4,4,4] parameter(1)
  k0 = f32[1,1,4,8] parameter(2)
  rs = f32[8,16] reduce-scatter(p0), dimensions={0}, replica_groups={{0}}, to_apply=sum
  conv = f32[1,4,4,8] convolution(a0, k0), window={size=1x1}, dim_labels=b01f_01io->b01f
  ROOT t = (f32[8,16], f32[1,4,4,8]) tuple(rs, conv)
})";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  CollectiveOverlapHoister hoister;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&hoister, module.get()));
  EXPECT_TRUE(changed);

  const HloInstruction* convolution = FindInstruction(module.get(), "conv");
  const HloInstruction* reduce_scatter = FindInstruction(module.get(), "rs");
  EXPECT_TRUE(HasControlPredecessor(convolution, reduce_scatter));
}

TEST_F(CollectiveOverlapHoisterTest, DoesNotHoistWhenComputeUsesCollective) {
  constexpr absl::string_view hlo_string = R"(
HloModule m

ENTRY e {
  p0 = f32[8,16] parameter(0)
  p1 = f32[16,16] parameter(1)
  ag = f32[8,16] all-gather(p0), dimensions={0}, replica_groups={{0}}
  ROOT d = f32[8,16] dot(ag, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
})";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  CollectiveOverlapHoister hoister;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&hoister, module.get()));
  EXPECT_FALSE(changed);

  const HloInstruction* dot = FindInstruction(module.get(), "d");
  EXPECT_TRUE(dot->control_predecessors().empty());
}

TEST_F(CollectiveOverlapHoisterTest, DoesNotHoistWhenCollectiveUsesCompute) {
  constexpr absl::string_view hlo_string = R"(
HloModule m

ENTRY e {
  p0 = f32[8,16] parameter(0)
  p1 = f32[16,16] parameter(1)
  d = f32[8,16] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT ag = f32[8,16] all-gather(d), dimensions={0}, replica_groups={{0}}
})";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  CollectiveOverlapHoister hoister;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&hoister, module.get()));
  EXPECT_FALSE(changed);

  const HloInstruction* dot = FindInstruction(module.get(), "d");
  EXPECT_TRUE(dot->control_predecessors().empty());
}

TEST_F(CollectiveOverlapHoisterTest, CrossingDependenciesDoNotCreateCycle) {
  // d1 reaches c2 and d2 reaches c1. Naively adding both c1->d1 and c2->d2
  // would close the cycle c1 -> d1 => c2 -> d2 => c1. The pass must add at
  // most one of the two edges and keep the graph acyclic.
  constexpr absl::string_view hlo_string = R"(
HloModule m

ENTRY e {
  p0 = f32[8,8] parameter(0)
  p1 = f32[8,8] parameter(1)
  d1 = f32[8,8] dot(p0, p0), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  d2 = f32[8,8] dot(p1, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  c1 = f32[8,8] all-gather(d2), dimensions={0}, replica_groups={{0}}
  c2 = f32[8,8] all-gather(d1), dimensions={0}, replica_groups={{0}}
  ROOT t = (f32[8,8], f32[8,8]) tuple(c1, c2)
})";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  CollectiveOverlapHoister hoister;
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&hoister, module.get()));
  EXPECT_TRUE(changed);

  const HloInstruction* dot1 = FindInstruction(module.get(), "d1");
  const HloInstruction* dot2 = FindInstruction(module.get(), "d2");
  const HloInstruction* collective1 = FindInstruction(module.get(), "c1");
  // Only the first eligible pair (c1 -> d1) may be linked; linking c2 -> d2
  // as well would create a cycle and must have been rejected.
  EXPECT_TRUE(HasControlPredecessor(dot1, collective1));
  EXPECT_TRUE(dot2->control_predecessors().empty());
  // Post-order construction fails on cyclic graphs, so this validates
  // acyclicity of the transformed computation.
  EXPECT_EQ(module->entry_computation()->MakeInstructionPostOrder().size(),
            module->entry_computation()->instruction_count());
}

TEST_F(CollectiveOverlapHoisterTest, RespectsMaxHoistsPerCompute) {
  constexpr absl::string_view hlo_string = R"(
HloModule m

ENTRY e {
  p0 = f32[8,16] parameter(0)
  p1 = f32[16,16] parameter(1)
  p2 = f32[8,16] parameter(2)
  ag0 = f32[8,16] all-gather(p2), dimensions={0}, replica_groups={{0}}
  ag1 = f32[8,16] all-gather(p2), dimensions={0}, replica_groups={{0}}
  ag2 = f32[8,16] all-gather(p2), dimensions={0}, replica_groups={{0}}
  d = f32[8,16] dot(p0, p1), lhs_contracting_dims={1}, rhs_contracting_dims={0}
  ROOT t = (f32[8,16], f32[8,16], f32[8,16], f32[8,16]) tuple(d, ag0, ag1, ag2)
})";
  TF_ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                          ParseAndReturnVerifiedModule(hlo_string));
  CollectiveOverlapHoister hoister(/*max_hoists_per_compute=*/2);
  TF_ASSERT_OK_AND_ASSIGN(bool changed, RunHloPass(&hoister, module.get()));
  EXPECT_TRUE(changed);

  const HloInstruction* dot = FindInstruction(module.get(), "d");
  EXPECT_EQ(dot->control_predecessors().size(), 2);
}

}  // namespace
}  // namespace xla
