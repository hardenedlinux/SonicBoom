// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Nala Ginrut <roy@hardenedlinux.org>
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

#include <sonicboom/compiler/SpirvGlueCodegen.h>

#include "llvm/Config/llvm-config.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Conversion/GPUToSPIRV/GPUToSPIRVPass.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Index/IR/IndexDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVDialect.h"
#include "mlir/Dialect/SPIRV/IR/SPIRVOps.h"
#include "mlir/Dialect/SPIRV/Transforms/Passes.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/SPIRV/Serialization.h"

#include <cstdio>
#include <string>

namespace sonicboom::compiler {
namespace {

// The glue kernels are emitted as direct SPIR-V dialect text: the module
// carries its descriptor set/binding layout, push constant block, workgroup
// shared variables, subgroup reduction and the physical compute ABI the
// Vulkan runtime already binds for the embedded GLSL shaders. The local size
// is baked into the module (`%cL` stride constant and the LocalSize execution
// mode); `@LS@` is substituted with the requested x dimension at compile time.

constexpr const char *kSiluMulTemplate = R"SBSPV(spirv.module Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {
  spirv.GlobalVariable @pc : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], i32 [12])>, PushConstant>
  spirv.GlobalVariable @gate bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
  spirv.GlobalVariable @up bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
  spirv.GlobalVariable @outv bind(0, 2) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
  spirv.GlobalVariable @gl_NumWorkGroups built_in("NumWorkgroups") : !spirv.ptr<vector<3xi32>, Input>
  spirv.GlobalVariable @gl_GlobalInvocationID built_in("GlobalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
  spirv.func @main() -> () "None" {
    %c0 = spirv.Constant 0 : i32
    %c1 = spirv.Constant 1 : i32
    %cL = spirv.Constant @LS@ : i32
    %cf1 = spirv.Constant 1.0 : f32
    %pcb = spirv.mlir.addressof @pc : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], i32 [12])>, PushConstant>
    %pcn_p = spirv.AccessChain %pcb[%c0] : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], i32 [12])>, PushConstant>, i32 -> !spirv.ptr<i32, PushConstant>
    %n = spirv.Load "PushConstant" %pcn_p : i32
    %wgb = spirv.mlir.addressof @gl_NumWorkGroups : !spirv.ptr<vector<3xi32>, Input>
    %wgx = spirv.AccessChain %wgb[%c0] : !spirv.ptr<vector<3xi32>, Input>, i32 -> !spirv.ptr<i32, Input>
    %nwg = spirv.Load "Input" %wgx : i32
    %stride = spirv.IMul %nwg, %cL : i32
    %gib = spirv.mlir.addressof @gl_GlobalInvocationID : !spirv.ptr<vector<3xi32>, Input>
    %gix = spirv.AccessChain %gib[%c0] : !spirv.ptr<vector<3xi32>, Input>, i32 -> !spirv.ptr<i32, Input>
    %gid = spirv.Load "Input" %gix : i32
    %iv = spirv.Variable init(%c0) : !spirv.ptr<i32, Function>
    spirv.Store "Function" %iv, %gid : i32
    spirv.mlir.loop {
      spirv.Branch ^bb1
      ^bb1:
      %v5 = spirv.Load "Function" %iv : i32
      %v6 = spirv.ULessThan %v5, %n : i32
      spirv.BranchConditional %v6, ^bb2, ^bb4
      ^bb2:
        %b_gate = spirv.mlir.addressof @gate : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
        %v7 = spirv.AccessChain %b_gate[%c0, %v5] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %v8 = spirv.Load "StorageBuffer" %v7 : f32
        %b_up = spirv.mlir.addressof @up : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
        %v9 = spirv.AccessChain %b_up[%c0, %v5] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %v10 = spirv.Load "StorageBuffer" %v9 : f32
        %v11 = spirv.FNegate %v8 : f32
        %v12 = spirv.GL.Exp %v11 : f32
        %v13 = spirv.FAdd %cf1, %v12 : f32
        %v14 = spirv.FDiv %v8, %v13 : f32
        %v15 = spirv.FMul %v14, %v10 : f32
        %bo = spirv.mlir.addressof @outv : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
        %v16 = spirv.AccessChain %bo[%c0, %v5] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %v16, %v15 : f32
        spirv.Branch ^bb3
      ^bb3:
        %v17 = spirv.Load "Function" %iv : i32
        %v18 = spirv.IAdd %v17, %stride : i32
        spirv.Store "Function" %iv, %v18 : i32
        spirv.Branch ^bb1
      ^bb4:
        spirv.mlir.merge
      }
    spirv.Return
  }
  spirv.EntryPoint "GLCompute" @main, @gl_NumWorkGroups, @gl_GlobalInvocationID
  spirv.ExecutionMode @main "LocalSize", @LS@, 1, 1
}
)SBSPV";

constexpr const char *kGeluMulTemplate = R"SBSPV(spirv.module Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {
  spirv.GlobalVariable @pc : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], i32 [12])>, PushConstant>
  spirv.GlobalVariable @gate bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
  spirv.GlobalVariable @up bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
  spirv.GlobalVariable @outv bind(0, 2) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
  spirv.GlobalVariable @gl_NumWorkGroups built_in("NumWorkgroups") : !spirv.ptr<vector<3xi32>, Input>
  spirv.GlobalVariable @gl_GlobalInvocationID built_in("GlobalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
  spirv.func @main() -> () "None" {
    %c0 = spirv.Constant 0 : i32
    %c1 = spirv.Constant 1 : i32
    %c16 = spirv.Constant 16 : i32
    %c23 = spirv.Constant 23 : i32
    %c8000 = spirv.Constant 32768 : i32
    %c7fffffff = spirv.Constant 2147483647 : i32
    %c7f800000 = spirv.Constant 2139095040 : i32
    %c800000 = spirv.Constant 8388608 : i32
    %c7fffff = spirv.Constant 8388607 : i32
    %c13 = spirv.Constant 13 : i32
    %c0fff = spirv.Constant 4095 : i32
    %c1000000 = spirv.Constant 16777216 : i32
    %c3ff = spirv.Constant 1023 : i32
    %c00800000 = spirv.Constant 8388608 : i32
    %cL = spirv.Constant @LS@ : i32
    %sm127 = spirv.Constant -127 : si32
    %sm14 = spirv.Constant -14 : si32
    %s15 = spirv.Constant 15 : si32
    %s31 = spirv.Constant 31 : si32
    %sm25 = spirv.Constant -25 : si32
    %s1 = spirv.Constant 1 : si32
    %s112 = spirv.Constant 112 : si32
    %cf1 = spirv.Constant 1.0 : f32
    %cf05 = spirv.Constant 0.5 : f32
    %cfm10 = spirv.Constant -10.0 : f32
    %cf10 = spirv.Constant 10.0 : f32
    %cf0 = spirv.Constant 0.0 : f32
    %cfc = spirv.Constant 0.79788456080286535587989211986876 : f32
    %cfk = spirv.Constant 0.044715 : f32
    %cfinv = spirv.Constant 5.9604644775390625e-08 : f32
    %iv = spirv.Variable init(%c0) : !spirv.ptr<i32, Function>
    %pcb = spirv.mlir.addressof @pc : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], i32 [12])>, PushConstant>
    %pcnp = spirv.AccessChain %pcb[%c0] : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], i32 [12])>, PushConstant>, i32 -> !spirv.ptr<i32, PushConstant>
    %n = spirv.Load "PushConstant" %pcnp : i32
    %wgb = spirv.mlir.addressof @gl_NumWorkGroups : !spirv.ptr<vector<3xi32>, Input>
    %wgx = spirv.AccessChain %wgb[%c0] : !spirv.ptr<vector<3xi32>, Input>, i32 -> !spirv.ptr<i32, Input>
    %nwg = spirv.Load "Input" %wgx : i32
    %stride = spirv.IMul %nwg, %cL : i32
    %gib = spirv.mlir.addressof @gl_GlobalInvocationID : !spirv.ptr<vector<3xi32>, Input>
    %gix = spirv.AccessChain %gib[%c0] : !spirv.ptr<vector<3xi32>, Input>, i32 -> !spirv.ptr<i32, Input>
    %gid = spirv.Load "Input" %gix : i32
    spirv.Store "Function" %iv, %gid : i32
    spirv.mlir.loop {
      spirv.Branch ^bb1
      ^bb1:
      %v5 = spirv.Load "Function" %iv : i32
      %v6 = spirv.ULessThan %v5, %n : i32
      spirv.BranchConditional %v6, ^bb2, ^bb4
      ^bb2:
        %bg = spirv.mlir.addressof @gate : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
        %v7 = spirv.AccessChain %bg[%c0, %v5] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %v8 = spirv.Load "StorageBuffer" %v7 : f32
        %bu = spirv.mlir.addressof @up : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
        %v9 = spirv.AccessChain %bu[%c0, %v5] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %v10 = spirv.Load "StorageBuffer" %v9 : f32
        %v11 = spirv.Bitcast %v8 : f32 to i32
        %v12 = spirv.ShiftRightLogical %v11, %c16 : i32, i32
        %v13 = spirv.BitwiseAnd %v12, %c8000 : i32
        %v14 = spirv.BitwiseAnd %v11, %c7fffffff : i32
        %v15 = spirv.UGreaterThanEqual %v14, %c7f800000 : i32
        %v16 = spirv.ULessThan %v14, %c00800000 : i32
        %v17 = spirv.ShiftLeftLogical %v13, %c16 : i32, i32
        %v18 = spirv.Bitcast %v17 : i32 to f32
        %v19 = spirv.ShiftRightLogical %v14, %c23 : i32, i32
        %v20 = spirv.Bitcast %v19 : i32 to si32
        %v21 = spirv.IAdd %v20, %sm127 : si32
        %v22 = spirv.BitwiseAnd %v14, %c7fffff : i32
        %v23 = spirv.SGreaterThanEqual %v21, %sm14 : si32
        %v24 = spirv.SGreaterThan %v21, %s15 : si32
        %v25 = spirv.BitwiseOr %c800000, %v22 : i32
        %v26 = spirv.ShiftRightLogical %v25, %c13 : i32, i32
        %v27 = spirv.BitwiseAnd %v26, %c1 : i32
        %v28 = spirv.IAdd %v25, %c0fff : i32
        %v29 = spirv.IAdd %v28, %v27 : i32
        %v30 = spirv.IAdd %v21, %s15 : si32
        %v31 = spirv.UGreaterThanEqual %v29, %c1000000 : i32
        %v32 = spirv.IAdd %v30, %s1 : si32
        %v33 = spirv.Select %v31, %v32, %v30 : i1, si32
        %v34 = spirv.ShiftRightLogical %v29, %c13 : i32, i32
        %v35 = spirv.BitwiseAnd %v34, %c3ff : i32
        %v36 = spirv.Select %v31, %c0, %v35 : i1, i32
        %v37 = spirv.IAdd %v33, %s112 : si32
        %v38 = spirv.Bitcast %v37 : si32 to i32
        %v39 = spirv.ShiftLeftLogical %v38, %c23 : i32, i32
        %v40 = spirv.ShiftLeftLogical %v36, %c13 : i32, i32
        %v41 = spirv.BitwiseOr %v17, %v39 : i32
        %v42 = spirv.BitwiseOr %v41, %v40 : i32
        %v43 = spirv.Bitcast %v42 : i32 to f32
        %v44 = spirv.SGreaterThanEqual %v33, %s31 : si32
        %v45 = spirv.LogicalOr %v24, %v44 : i1
        %v46 = spirv.BitwiseOr %v17, %c7f800000 : i32
        %v47 = spirv.Bitcast %v46 : i32 to f32
        %v48 = spirv.Select %v45, %v47, %v43 : i1, f32
        %v49 = spirv.SLessThan %v21, %sm25 : si32
        %v50 = spirv.IAdd %v21, %s1 : si32
        %v51 = spirv.SNegate %v50 : si32
        %v52 = spirv.Bitcast %v51 : si32 to i32
        %v53 = spirv.LogicalOr %v23, %v49 : i1
        %v54 = spirv.Select %v53, %c1, %v52 : i1, i32
        %v55 = spirv.ShiftRightLogical %v25, %v54 : i32, i32
        %v56 = spirv.ShiftLeftLogical %c1, %v54 : i32, i32
        %v57 = spirv.ISub %v56, %c1 : i32
        %v58 = spirv.BitwiseAnd %v25, %v57 : i32
        %v59 = spirv.ISub %v54, %c1 : i32
        %v60 = spirv.ShiftLeftLogical %c1, %v59 : i32, i32
        %v61 = spirv.UGreaterThan %v58, %v60 : i32
        %v62 = spirv.IEqual %v58, %v60 : i32
        %v63 = spirv.BitwiseAnd %v55, %c1 : i32
        %v64 = spirv.INotEqual %v63, %c0 : i32
        %v65 = spirv.LogicalAnd %v62, %v64 : i1
        %v66 = spirv.LogicalOr %v61, %v65 : i1
        %v67 = spirv.IAdd %v55, %c1 : i32
        %v68 = spirv.Select %v66, %v67, %v55 : i1, i32
        %v69 = spirv.ConvertUToF %v68 : i32 to f32
        %v70 = spirv.FMul %v69, %cfinv : f32
        %v71 = spirv.FNegate %v70 : f32
        %v72 = spirv.INotEqual %v13, %c0 : i32
        %v73 = spirv.Select %v72, %v71, %v70 : i1, f32
        %v74 = spirv.IEqual %v68, %c0 : i32
        %v75 = spirv.Select %v74, %v18, %v73 : i1, f32
        %v76 = spirv.Select %v49, %v18, %v75 : i1, f32
        %v77 = spirv.Select %v23, %v48, %v76 : i1, f32
        %v78 = spirv.Select %v16, %v18, %v77 : i1, f32
        %v79 = spirv.Select %v15, %v8, %v78 : i1, f32
        %v80 = spirv.FMul %cfk, %v79 : f32
        %v81 = spirv.FMul %v80, %v79 : f32
        %v82 = spirv.FAdd %cf1, %v81 : f32
        %v83 = spirv.FMul %cfc, %v79 : f32
        %v84 = spirv.FMul %v83, %v82 : f32
        %v85 = spirv.GL.Tanh %v84 : f32
        %v86 = spirv.FAdd %cf1, %v85 : f32
        %v87 = spirv.FMul %cf05, %v79 : f32
        %v88 = spirv.FMul %v87, %v86 : f32
        %v89 = spirv.Bitcast %v88 : f32 to i32
        %v90 = spirv.ShiftRightLogical %v89, %c16 : i32, i32
        %v91 = spirv.BitwiseAnd %v90, %c8000 : i32
        %v92 = spirv.BitwiseAnd %v89, %c7fffffff : i32
        %v93 = spirv.UGreaterThanEqual %v92, %c7f800000 : i32
        %v94 = spirv.ULessThan %v92, %c00800000 : i32
        %v95 = spirv.ShiftLeftLogical %v91, %c16 : i32, i32
        %v96 = spirv.Bitcast %v95 : i32 to f32
        %v97 = spirv.ShiftRightLogical %v92, %c23 : i32, i32
        %v98 = spirv.Bitcast %v97 : i32 to si32
        %v99 = spirv.IAdd %v98, %sm127 : si32
        %v100 = spirv.BitwiseAnd %v92, %c7fffff : i32
        %v101 = spirv.SGreaterThanEqual %v99, %sm14 : si32
        %v102 = spirv.SGreaterThan %v99, %s15 : si32
        %v103 = spirv.BitwiseOr %c800000, %v100 : i32
        %v104 = spirv.ShiftRightLogical %v103, %c13 : i32, i32
        %v105 = spirv.BitwiseAnd %v104, %c1 : i32
        %v106 = spirv.IAdd %v103, %c0fff : i32
        %v107 = spirv.IAdd %v106, %v105 : i32
        %v108 = spirv.IAdd %v99, %s15 : si32
        %v109 = spirv.UGreaterThanEqual %v107, %c1000000 : i32
        %v110 = spirv.IAdd %v108, %s1 : si32
        %v111 = spirv.Select %v109, %v110, %v108 : i1, si32
        %v112 = spirv.ShiftRightLogical %v107, %c13 : i32, i32
        %v113 = spirv.BitwiseAnd %v112, %c3ff : i32
        %v114 = spirv.Select %v109, %c0, %v113 : i1, i32
        %v115 = spirv.IAdd %v111, %s112 : si32
        %v116 = spirv.Bitcast %v115 : si32 to i32
        %v117 = spirv.ShiftLeftLogical %v116, %c23 : i32, i32
        %v118 = spirv.ShiftLeftLogical %v114, %c13 : i32, i32
        %v119 = spirv.BitwiseOr %v95, %v117 : i32
        %v120 = spirv.BitwiseOr %v119, %v118 : i32
        %v121 = spirv.Bitcast %v120 : i32 to f32
        %v122 = spirv.SGreaterThanEqual %v111, %s31 : si32
        %v123 = spirv.LogicalOr %v102, %v122 : i1
        %v124 = spirv.BitwiseOr %v95, %c7f800000 : i32
        %v125 = spirv.Bitcast %v124 : i32 to f32
        %v126 = spirv.Select %v123, %v125, %v121 : i1, f32
        %v127 = spirv.SLessThan %v99, %sm25 : si32
        %v128 = spirv.IAdd %v99, %s1 : si32
        %v129 = spirv.SNegate %v128 : si32
        %v130 = spirv.Bitcast %v129 : si32 to i32
        %v131 = spirv.LogicalOr %v101, %v127 : i1
        %v132 = spirv.Select %v131, %c1, %v130 : i1, i32
        %v133 = spirv.ShiftRightLogical %v103, %v132 : i32, i32
        %v134 = spirv.ShiftLeftLogical %c1, %v132 : i32, i32
        %v135 = spirv.ISub %v134, %c1 : i32
        %v136 = spirv.BitwiseAnd %v103, %v135 : i32
        %v137 = spirv.ISub %v132, %c1 : i32
        %v138 = spirv.ShiftLeftLogical %c1, %v137 : i32, i32
        %v139 = spirv.UGreaterThan %v136, %v138 : i32
        %v140 = spirv.IEqual %v136, %v138 : i32
        %v141 = spirv.BitwiseAnd %v133, %c1 : i32
        %v142 = spirv.INotEqual %v141, %c0 : i32
        %v143 = spirv.LogicalAnd %v140, %v142 : i1
        %v144 = spirv.LogicalOr %v139, %v143 : i1
        %v145 = spirv.IAdd %v133, %c1 : i32
        %v146 = spirv.Select %v144, %v145, %v133 : i1, i32
        %v147 = spirv.ConvertUToF %v146 : i32 to f32
        %v148 = spirv.FMul %v147, %cfinv : f32
        %v149 = spirv.FNegate %v148 : f32
        %v150 = spirv.INotEqual %v91, %c0 : i32
        %v151 = spirv.Select %v150, %v149, %v148 : i1, f32
        %v152 = spirv.IEqual %v146, %c0 : i32
        %v153 = spirv.Select %v152, %v96, %v151 : i1, f32
        %v154 = spirv.Select %v127, %v96, %v153 : i1, f32
        %v155 = spirv.Select %v101, %v126, %v154 : i1, f32
        %v156 = spirv.Select %v94, %v96, %v155 : i1, f32
        %v157 = spirv.Select %v93, %v88, %v156 : i1, f32
        %v158 = spirv.FOrdLessThanEqual %v8, %cfm10 : f32
        %v159 = spirv.FOrdGreaterThanEqual %v8, %cf10 : f32
        %v160 = spirv.Select %v158, %cf0, %v157 : i1, f32
        %v161 = spirv.Select %v159, %v8, %v160 : i1, f32
        %v162 = spirv.FMul %v161, %v10 : f32
        %bo = spirv.mlir.addressof @outv : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
        %v163 = spirv.AccessChain %bo[%c0, %v5] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %v163, %v162 : f32
        spirv.Branch ^bb3
      ^bb3:
        %v164 = spirv.Load "Function" %iv : i32
        %v165 = spirv.IAdd %v164, %stride : i32
        spirv.Store "Function" %iv, %v165 : i32
        spirv.Branch ^bb1
      ^bb4:
        spirv.mlir.merge
      }
    spirv.Return
  }
  spirv.EntryPoint "GLCompute" @main, @gl_NumWorkGroups, @gl_GlobalInvocationID
  spirv.ExecutionMode @main "LocalSize", @LS@, 1, 1
}
)SBSPV";

constexpr const char *kRmsNormAddTemplate = R"SBSPV(spirv.module Logical GLSL450 requires #spirv.vce<v1.3, [Shader, GroupNonUniform, GroupNonUniformArithmetic], []> {
  spirv.GlobalVariable @pc : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], f32 [12], f32 [16], f32 [20], i32 [24], i32 [28])>, PushConstant>
  spirv.GlobalVariable @x bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
  spirv.GlobalVariable @weight1 bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
  spirv.GlobalVariable @r bind(0, 2) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
  spirv.GlobalVariable @out1 bind(0, 3) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
  spirv.GlobalVariable @weight2 bind(0, 4) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
  spirv.GlobalVariable @out2 bind(0, 5) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
  spirv.GlobalVariable @s_part : !spirv.ptr<!spirv.array<256 x f32>, Workgroup>
  spirv.GlobalVariable @s_inv : !spirv.ptr<f32, Workgroup>
  spirv.GlobalVariable @gl_NumWorkGroups built_in("NumWorkgroups") : !spirv.ptr<vector<3xi32>, Input>
  spirv.GlobalVariable @gl_WorkGroupID built_in("WorkgroupId") : !spirv.ptr<vector<3xi32>, Input>
  spirv.GlobalVariable @gl_LocalInvocationID built_in("LocalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
  spirv.GlobalVariable @gl_SubgroupId built_in("SubgroupId") : !spirv.ptr<i32, Input>
  spirv.GlobalVariable @gl_NumSubgroups built_in("NumSubgroups") : !spirv.ptr<i32, Input>
  spirv.GlobalVariable @gl_SubgroupLocalInvocationId built_in("SubgroupLocalInvocationId") : !spirv.ptr<i32, Input>
  spirv.func @main() -> () "None" {
    %c0 = spirv.Constant 0 : i32
    %c1 = spirv.Constant 1 : i32
    %cL = spirv.Constant @LS@ : i32
    %c2 = spirv.Constant 2 : i32
    %c4 = spirv.Constant 4 : i32
    %c8 = spirv.Constant 8 : i32
    %c16 = spirv.Constant 16 : i32
    %c32 = spirv.Constant 32 : i32
    %c256 = spirv.Constant 256 : i32
    %cf0 = spirv.Constant 0.0 : f32
    %cff = spirv.Constant 1.0 : f32
    %rowv = spirv.Variable init(%c0) : !spirv.ptr<i32, Function>
    %iv = spirv.Variable init(%c0) : !spirv.ptr<i32, Function>
    %iv2 = spirv.Variable init(%c0) : !spirv.ptr<i32, Function>
    %accv = spirv.Variable init(%cf0) : !spirv.ptr<f32, Function>
    %totv = spirv.Variable init(%cf0) : !spirv.ptr<f32, Function>
    %pcb = spirv.mlir.addressof @pc : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], f32 [12], f32 [16], f32 [20], i32 [24], i32 [28])>, PushConstant>
    %cm1 = spirv.Constant 1 : i32
    %cm2 = spirv.Constant 2 : i32
    %cm3 = spirv.Constant 3 : i32
    %cm4 = spirv.Constant 4 : i32
    %cm5 = spirv.Constant 5 : i32
    %cm6 = spirv.Constant 6 : i32
    %cm7 = spirv.Constant 7 : i32
    %v1 = spirv.AccessChain %pcb[%c0] : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], f32 [12], f32 [16], f32 [20], i32 [24], i32 [28])>, PushConstant>, i32 -> !spirv.ptr<i32, PushConstant>
    %n_rows = spirv.Load "PushConstant" %v1 : i32
    %v2 = spirv.AccessChain %pcb[%c1] : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], f32 [12], f32 [16], f32 [20], i32 [24], i32 [28])>, PushConstant>, i32 -> !spirv.ptr<i32, PushConstant>
    %dim = spirv.Load "PushConstant" %v2 : i32
    %v3 = spirv.AccessChain %pcb[%c2] : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], f32 [12], f32 [16], f32 [20], i32 [24], i32 [28])>, PushConstant>, i32 -> !spirv.ptr<i32, PushConstant>
    %flags = spirv.Load "PushConstant" %v3 : i32
    %v4 = spirv.AccessChain %pcb[%cm3] : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], f32 [12], f32 [16], f32 [20], i32 [24], i32 [28])>, PushConstant>, i32 -> !spirv.ptr<f32, PushConstant>
    %eps = spirv.Load "PushConstant" %v4 : f32
    %v5 = spirv.AccessChain %pcb[%cm4] : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], f32 [12], f32 [16], f32 [20], i32 [24], i32 [28])>, PushConstant>, i32 -> !spirv.ptr<f32, PushConstant>
    %scale_pre = spirv.Load "PushConstant" %v5 : f32
    %v6 = spirv.AccessChain %pcb[%cm5] : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], f32 [12], f32 [16], f32 [20], i32 [24], i32 [28])>, PushConstant>, i32 -> !spirv.ptr<f32, PushConstant>
    %scale_post = spirv.Load "PushConstant" %v6 : f32
    %bb_wgid = spirv.mlir.addressof @gl_WorkGroupID : !spirv.ptr<vector<3xi32>, Input>
    %v7 = spirv.AccessChain %bb_wgid[%c0] : !spirv.ptr<vector<3xi32>, Input>, i32 -> !spirv.ptr<i32, Input>
    %v8 = spirv.Load "Input" %v7 : i32
    %bb_tid = spirv.mlir.addressof @gl_LocalInvocationID : !spirv.ptr<vector<3xi32>, Input>
    %v9 = spirv.AccessChain %bb_tid[%c0] : !spirv.ptr<vector<3xi32>, Input>, i32 -> !spirv.ptr<i32, Input>
    %v10 = spirv.Load "Input" %v9 : i32
    %bb_nwg = spirv.mlir.addressof @gl_NumWorkGroups : !spirv.ptr<vector<3xi32>, Input>
    %v11 = spirv.AccessChain %bb_nwg[%c0] : !spirv.ptr<vector<3xi32>, Input>, i32 -> !spirv.ptr<i32, Input>
    %v12 = spirv.Load "Input" %v11 : i32
    %bs_sid = spirv.mlir.addressof @gl_SubgroupId : !spirv.ptr<i32, Input>
    %v13 = spirv.Load "Input" %bs_sid : i32
    %bs_nsub = spirv.mlir.addressof @gl_NumSubgroups : !spirv.ptr<i32, Input>
    %v14 = spirv.Load "Input" %bs_nsub : i32
    %bs_slid = spirv.mlir.addressof @gl_SubgroupLocalInvocationId : !spirv.ptr<i32, Input>
    %v15 = spirv.Load "Input" %bs_slid : i32
    %v16 = spirv.BitwiseAnd %flags, %c1 : i32
    %v17 = spirv.INotEqual %v16, %c0 : i32
    %v18 = spirv.BitwiseAnd %flags, %c2 : i32
    %v19 = spirv.INotEqual %v18, %c0 : i32
    %v20 = spirv.BitwiseAnd %flags, %c4 : i32
    %v21 = spirv.INotEqual %v20, %c0 : i32
    %v22 = spirv.BitwiseAnd %flags, %c8 : i32
    %v23 = spirv.INotEqual %v22, %c0 : i32
    %v24 = spirv.BitwiseAnd %flags, %c16 : i32
    %v25 = spirv.INotEqual %v24, %c0 : i32
    %v26 = spirv.BitwiseAnd %flags, %c32 : i32
    %v27 = spirv.INotEqual %v26, %c0 : i32
    %v28 = spirv.IEqual %v15, %c0 : i32
    %v29 = spirv.IEqual %v10, %c0 : i32
    %v30 = spirv.ConvertUToF %dim : i32 to f32
    %v31 = spirv.mlir.addressof @s_part : !spirv.ptr<!spirv.array<256 x f32>, Workgroup>
    %v32 = spirv.mlir.addressof @s_inv : !spirv.ptr<f32, Workgroup>
    spirv.Store "Function" %rowv, %v8 : i32
    spirv.mlir.loop {
      spirv.Branch ^bb33
      ^bb33:
      %v37 = spirv.Load "Function" %rowv : i32
      %v38 = spirv.ULessThan %v37, %n_rows : i32
      spirv.BranchConditional %v38, ^bb34, ^bb36
      ^bb34:
        %v39 = spirv.IMul %v37, %dim : i32
        spirv.mlir.selection {
          spirv.BranchConditional %v27, ^bb40, ^bb41
          ^bb40:
            spirv.mlir.selection {
              spirv.BranchConditional %v19, ^bb43, ^bb44
              ^bb43:
                spirv.Store "Function" %accv, %cf0 : f32
                spirv.Store "Function" %iv, %v10 : i32
                spirv.mlir.loop {
                  spirv.Branch ^bb46
                  ^bb46:
                  %v50 = spirv.Load "Function" %iv : i32
                  %v51 = spirv.ULessThan %v50, %dim : i32
                  spirv.BranchConditional %v51, ^bb47, ^bb49
                  ^bb47:
                    %v52 = spirv.IAdd %v39, %v50 : i32
                    %b_x = spirv.mlir.addressof @x : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v53 = spirv.AccessChain %b_x[%c0, %v52] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v54 = spirv.Load "StorageBuffer" %v53 : f32
                    %b_r = spirv.mlir.addressof @r : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v55 = spirv.AccessChain %b_r[%c0, %v52] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v56 = spirv.Load "StorageBuffer" %v55 : f32
                    %v57 = spirv.FAdd %v54, %v56 : f32
                    %v58 = spirv.Select %v17, %v57, %v54 : i1, f32
                    %b_out1 = spirv.mlir.addressof @out1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
                    %v59 = spirv.AccessChain %b_out1[%c0, %v52] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    spirv.Store "StorageBuffer" %v59, %v58 : f32
                    %v60 = spirv.FMul %v58, %v58 : f32
                    %v61 = spirv.Load "Function" %accv : f32
                    %v62 = spirv.FAdd %v61, %v60 : f32
                    spirv.Store "Function" %accv, %v62 : f32
                    spirv.Branch ^bb48
                  ^bb48:
                    %v63 = spirv.Load "Function" %iv : i32
                    %v64 = spirv.IAdd %v63, %cL : i32
                    spirv.Store "Function" %iv, %v64 : i32
                    spirv.Branch ^bb46
                  ^bb49:
                    spirv.mlir.merge
                  }
                %v65 = spirv.Load "Function" %accv : f32
                %v66 = spirv.GroupNonUniformFAdd <Subgroup> <Reduce> %v65 : f32 -> f32
                spirv.mlir.selection {
                  spirv.BranchConditional %v28, ^bb67, ^bb68
                  ^bb67:
                    %v70 = spirv.AccessChain %v31[%v13] : !spirv.ptr<!spirv.array<256 x f32>, Workgroup>, i32 -> !spirv.ptr<f32, Workgroup>
                    spirv.Store "Workgroup" %v70, %v66 : f32
                    spirv.Branch ^bb69
                  ^bb68:
                    spirv.Branch ^bb69
                  ^bb69:
                    spirv.mlir.merge
                  }
                spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>
                spirv.mlir.selection {
                  spirv.BranchConditional %v29, ^bb71, ^bb72
                  ^bb71:
                    spirv.Store "Function" %totv, %cf0 : f32
                    spirv.Store "Function" %iv2, %c0 : i32
                    spirv.mlir.loop {
                      spirv.Branch ^bb74
                      ^bb74:
                      %v78 = spirv.Load "Function" %iv2 : i32
                      %v79 = spirv.ULessThan %v78, %v14 : i32
                      spirv.BranchConditional %v79, ^bb75, ^bb77
                      ^bb75:
                        %v80 = spirv.AccessChain %v31[%v78] : !spirv.ptr<!spirv.array<256 x f32>, Workgroup>, i32 -> !spirv.ptr<f32, Workgroup>
                        %v81 = spirv.Load "Workgroup" %v80 : f32
                        %v82 = spirv.Load "Function" %totv : f32
                        %v83 = spirv.FAdd %v82, %v81 : f32
                        spirv.Store "Function" %totv, %v83 : f32
                        spirv.Branch ^bb76
                      ^bb76:
                        %v84 = spirv.Load "Function" %iv2 : i32
                        %v85 = spirv.IAdd %v84, %c1 : i32
                        spirv.Store "Function" %iv2, %v85 : i32
                        spirv.Branch ^bb74
                      ^bb77:
                        spirv.mlir.merge
                      }
                    %v86 = spirv.Load "Function" %totv : f32
                    %v87 = spirv.FDiv %v86, %v30 : f32
                    %v88 = spirv.FAdd %v87, %eps : f32
                    %v89 = spirv.GL.InverseSqrt %v88 : f32
                    spirv.Store "Workgroup" %v32, %v89 : f32
                    spirv.Branch ^bb73
                  ^bb72:
                    spirv.Branch ^bb73
                  ^bb73:
                    spirv.mlir.merge
                  }
                spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>
                %v90 = spirv.Load "Workgroup" %v32 : f32
                spirv.Store "Function" %iv, %v10 : i32
                spirv.mlir.loop {
                  spirv.Branch ^bb91
                  ^bb91:
                  %v95 = spirv.Load "Function" %iv : i32
                  %v96 = spirv.ULessThan %v95, %dim : i32
                  spirv.BranchConditional %v96, ^bb92, ^bb94
                  ^bb92:
                    %v97 = spirv.IAdd %v39, %v95 : i32
                    %b_x = spirv.mlir.addressof @x : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v98 = spirv.AccessChain %b_x[%c0, %v97] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v99 = spirv.Load "StorageBuffer" %v98 : f32
                    %b_r = spirv.mlir.addressof @r : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v100 = spirv.AccessChain %b_r[%c0, %v97] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v101 = spirv.Load "StorageBuffer" %v100 : f32
                    %v102 = spirv.FAdd %v99, %v101 : f32
                    %v103 = spirv.Select %v17, %v102, %v99 : i1, f32
                    %v104 = spirv.FMul %v103, %v90 : f32
                    %b_weight2 = spirv.mlir.addressof @weight2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v105 = spirv.AccessChain %b_weight2[%c0, %v95] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v106 = spirv.Load "StorageBuffer" %v105 : f32
                    %v107 = spirv.FMul %v104, %v106 : f32
                    %b_out2 = spirv.mlir.addressof @out2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
                    %v108 = spirv.AccessChain %b_out2[%c0, %v97] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    spirv.Store "StorageBuffer" %v108, %v107 : f32
                    spirv.Branch ^bb93
                  ^bb93:
                    %v109 = spirv.Load "Function" %iv : i32
                    %v110 = spirv.IAdd %v109, %cL : i32
                    spirv.Store "Function" %iv, %v110 : i32
                    spirv.Branch ^bb91
                  ^bb94:
                    spirv.mlir.merge
                  }
                spirv.Branch ^bb45
              ^bb44:
                spirv.Store "Function" %iv, %v10 : i32
                spirv.mlir.loop {
                  spirv.Branch ^bb111
                  ^bb111:
                  %v115 = spirv.Load "Function" %iv : i32
                  %v116 = spirv.ULessThan %v115, %dim : i32
                  spirv.BranchConditional %v116, ^bb112, ^bb114
                  ^bb112:
                    %v117 = spirv.IAdd %v39, %v115 : i32
                    %b_x = spirv.mlir.addressof @x : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v118 = spirv.AccessChain %b_x[%c0, %v117] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v119 = spirv.Load "StorageBuffer" %v118 : f32
                    %b_r = spirv.mlir.addressof @r : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v120 = spirv.AccessChain %b_r[%c0, %v117] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v121 = spirv.Load "StorageBuffer" %v120 : f32
                    %v122 = spirv.FAdd %v119, %v121 : f32
                    %v123 = spirv.Select %v17, %v122, %v119 : i1, f32
                    %b_out1 = spirv.mlir.addressof @out1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
                    %v124 = spirv.AccessChain %b_out1[%c0, %v117] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    spirv.Store "StorageBuffer" %v124, %v123 : f32
                    spirv.Branch ^bb113
                  ^bb113:
                    %v125 = spirv.Load "Function" %iv : i32
                    %v126 = spirv.IAdd %v125, %cL : i32
                    spirv.Store "Function" %iv, %v126 : i32
                    spirv.Branch ^bb111
                  ^bb114:
                    spirv.mlir.merge
                  }
                spirv.Branch ^bb45
              ^bb45:
                spirv.mlir.merge
              }
            spirv.Branch ^bb42
          ^bb41:
            spirv.Store "Function" %accv, %cf0 : f32
            spirv.Store "Function" %iv, %v10 : i32
            spirv.mlir.loop {
              spirv.Branch ^bb127
              ^bb127:
              %v131 = spirv.Load "Function" %iv : i32
              %v132 = spirv.ULessThan %v131, %dim : i32
              spirv.BranchConditional %v132, ^bb128, ^bb130
              ^bb128:
                %v133 = spirv.IAdd %v39, %v131 : i32
                %b_x = spirv.mlir.addressof @x : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                %v134 = spirv.AccessChain %b_x[%c0, %v133] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                %v135 = spirv.Load "StorageBuffer" %v134 : f32
                %v136 = spirv.FMul %v135, %scale_pre : f32
                %v137 = spirv.Select %v23, %v136, %v135 : i1, f32
                %v138 = spirv.FMul %v137, %v137 : f32
                %v139 = spirv.Load "Function" %accv : f32
                %v140 = spirv.FAdd %v139, %v138 : f32
                spirv.Store "Function" %accv, %v140 : f32
                spirv.Branch ^bb129
              ^bb129:
                %v141 = spirv.Load "Function" %iv : i32
                %v142 = spirv.IAdd %v141, %cL : i32
                spirv.Store "Function" %iv, %v142 : i32
                spirv.Branch ^bb127
              ^bb130:
                spirv.mlir.merge
              }
            %v143 = spirv.Load "Function" %accv : f32
            %v144 = spirv.GroupNonUniformFAdd <Subgroup> <Reduce> %v143 : f32 -> f32
            spirv.mlir.selection {
              spirv.BranchConditional %v28, ^bb145, ^bb146
              ^bb145:
                %v148 = spirv.AccessChain %v31[%v13] : !spirv.ptr<!spirv.array<256 x f32>, Workgroup>, i32 -> !spirv.ptr<f32, Workgroup>
                spirv.Store "Workgroup" %v148, %v144 : f32
                spirv.Branch ^bb147
              ^bb146:
                spirv.Branch ^bb147
              ^bb147:
                spirv.mlir.merge
              }
            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>
            spirv.mlir.selection {
              spirv.BranchConditional %v29, ^bb149, ^bb150
              ^bb149:
                spirv.Store "Function" %totv, %cf0 : f32
                spirv.Store "Function" %iv2, %c0 : i32
                spirv.mlir.loop {
                  spirv.Branch ^bb152
                  ^bb152:
                  %v156 = spirv.Load "Function" %iv2 : i32
                  %v157 = spirv.ULessThan %v156, %v14 : i32
                  spirv.BranchConditional %v157, ^bb153, ^bb155
                  ^bb153:
                    %v158 = spirv.AccessChain %v31[%v156] : !spirv.ptr<!spirv.array<256 x f32>, Workgroup>, i32 -> !spirv.ptr<f32, Workgroup>
                    %v159 = spirv.Load "Workgroup" %v158 : f32
                    %v160 = spirv.Load "Function" %totv : f32
                    %v161 = spirv.FAdd %v160, %v159 : f32
                    spirv.Store "Function" %totv, %v161 : f32
                    spirv.Branch ^bb154
                  ^bb154:
                    %v162 = spirv.Load "Function" %iv2 : i32
                    %v163 = spirv.IAdd %v162, %c1 : i32
                    spirv.Store "Function" %iv2, %v163 : i32
                    spirv.Branch ^bb152
                  ^bb155:
                    spirv.mlir.merge
                  }
                %v164 = spirv.Load "Function" %totv : f32
                %v165 = spirv.FDiv %v164, %v30 : f32
                %v166 = spirv.FAdd %v165, %eps : f32
                %v167 = spirv.GL.InverseSqrt %v166 : f32
                spirv.Store "Workgroup" %v32, %v167 : f32
                spirv.Branch ^bb151
              ^bb150:
                spirv.Branch ^bb151
              ^bb151:
                spirv.mlir.merge
              }
            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>
            %v168 = spirv.Load "Workgroup" %v32 : f32
            spirv.mlir.selection {
              spirv.BranchConditional %v19, ^bb169, ^bb170
              ^bb169:
                spirv.Store "Function" %accv, %cf0 : f32
                spirv.Store "Function" %iv, %v10 : i32
                spirv.mlir.loop {
                  spirv.Branch ^bb172
                  ^bb172:
                  %v176 = spirv.Load "Function" %iv : i32
                  %v177 = spirv.ULessThan %v176, %dim : i32
                  spirv.BranchConditional %v177, ^bb173, ^bb175
                  ^bb173:
                    %v178 = spirv.IAdd %v39, %v176 : i32
                    %b_x = spirv.mlir.addressof @x : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v179 = spirv.AccessChain %b_x[%c0, %v178] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v180 = spirv.Load "StorageBuffer" %v179 : f32
                    %v181 = spirv.FMul %v180, %scale_pre : f32
                    %v182 = spirv.Select %v23, %v181, %v180 : i1, f32
                    %v183 = spirv.FMul %v182, %v168 : f32
                    %b_weight1 = spirv.mlir.addressof @weight1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v184 = spirv.AccessChain %b_weight1[%c0, %v176] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v185 = spirv.Load "StorageBuffer" %v184 : f32
                    %v186 = spirv.FMul %v183, %v185 : f32
                    %b_r = spirv.mlir.addressof @r : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v187 = spirv.AccessChain %b_r[%c0, %v178] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v188 = spirv.Load "StorageBuffer" %v187 : f32
                    %v189 = spirv.FAdd %v186, %v188 : f32
                    %v190 = spirv.Select %v17, %v189, %v186 : i1, f32
                    %v191 = spirv.FMul %v190, %scale_post : f32
                    %v192 = spirv.Select %v21, %v191, %v190 : i1, f32
                    %b_out1 = spirv.mlir.addressof @out1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
                    %v193 = spirv.AccessChain %b_out1[%c0, %v178] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    spirv.Store "StorageBuffer" %v193, %v192 : f32
                    %v194 = spirv.FMul %v192, %v192 : f32
                    %v195 = spirv.Load "Function" %accv : f32
                    %v196 = spirv.FAdd %v195, %v194 : f32
                    spirv.Store "Function" %accv, %v196 : f32
                    spirv.Branch ^bb174
                  ^bb174:
                    %v197 = spirv.Load "Function" %iv : i32
                    %v198 = spirv.IAdd %v197, %cL : i32
                    spirv.Store "Function" %iv, %v198 : i32
                    spirv.Branch ^bb172
                  ^bb175:
                    spirv.mlir.merge
                  }
                %v199 = spirv.Load "Function" %accv : f32
                %v200 = spirv.GroupNonUniformFAdd <Subgroup> <Reduce> %v199 : f32 -> f32
                spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>
                spirv.mlir.selection {
                  spirv.BranchConditional %v28, ^bb201, ^bb202
                  ^bb201:
                    %v204 = spirv.AccessChain %v31[%v13] : !spirv.ptr<!spirv.array<256 x f32>, Workgroup>, i32 -> !spirv.ptr<f32, Workgroup>
                    spirv.Store "Workgroup" %v204, %v200 : f32
                    spirv.Branch ^bb203
                  ^bb202:
                    spirv.Branch ^bb203
                  ^bb203:
                    spirv.mlir.merge
                  }
                spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>
                spirv.mlir.selection {
                  spirv.BranchConditional %v29, ^bb205, ^bb206
                  ^bb205:
                    spirv.Store "Function" %totv, %cf0 : f32
                    spirv.Store "Function" %iv2, %c0 : i32
                    spirv.mlir.loop {
                      spirv.Branch ^bb208
                      ^bb208:
                      %v212 = spirv.Load "Function" %iv2 : i32
                      %v213 = spirv.ULessThan %v212, %v14 : i32
                      spirv.BranchConditional %v213, ^bb209, ^bb211
                      ^bb209:
                        %v214 = spirv.AccessChain %v31[%v212] : !spirv.ptr<!spirv.array<256 x f32>, Workgroup>, i32 -> !spirv.ptr<f32, Workgroup>
                        %v215 = spirv.Load "Workgroup" %v214 : f32
                        %v216 = spirv.Load "Function" %totv : f32
                        %v217 = spirv.FAdd %v216, %v215 : f32
                        spirv.Store "Function" %totv, %v217 : f32
                        spirv.Branch ^bb210
                      ^bb210:
                        %v218 = spirv.Load "Function" %iv2 : i32
                        %v219 = spirv.IAdd %v218, %c1 : i32
                        spirv.Store "Function" %iv2, %v219 : i32
                        spirv.Branch ^bb208
                      ^bb211:
                        spirv.mlir.merge
                      }
                    %v220 = spirv.Load "Function" %totv : f32
                    %v221 = spirv.FDiv %v220, %v30 : f32
                    %v222 = spirv.FAdd %v221, %eps : f32
                    %v223 = spirv.GL.InverseSqrt %v222 : f32
                    spirv.Store "Workgroup" %v32, %v223 : f32
                    spirv.Branch ^bb207
                  ^bb206:
                    spirv.Branch ^bb207
                  ^bb207:
                    spirv.mlir.merge
                  }
                spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>
                %v224 = spirv.Load "Workgroup" %v32 : f32
                spirv.Store "Function" %iv, %v10 : i32
                spirv.mlir.loop {
                  spirv.Branch ^bb225
                  ^bb225:
                  %v229 = spirv.Load "Function" %iv : i32
                  %v230 = spirv.ULessThan %v229, %dim : i32
                  spirv.BranchConditional %v230, ^bb226, ^bb228
                  ^bb226:
                    %v231 = spirv.IAdd %v39, %v229 : i32
                    %b_x = spirv.mlir.addressof @x : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v232 = spirv.AccessChain %b_x[%c0, %v231] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v233 = spirv.Load "StorageBuffer" %v232 : f32
                    %v234 = spirv.FMul %v233, %scale_pre : f32
                    %v235 = spirv.Select %v23, %v234, %v233 : i1, f32
                    %v236 = spirv.FMul %v235, %v168 : f32
                    %b_weight1 = spirv.mlir.addressof @weight1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v237 = spirv.AccessChain %b_weight1[%c0, %v229] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v238 = spirv.Load "StorageBuffer" %v237 : f32
                    %v239 = spirv.FMul %v236, %v238 : f32
                    %b_r = spirv.mlir.addressof @r : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v240 = spirv.AccessChain %b_r[%c0, %v231] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v241 = spirv.Load "StorageBuffer" %v240 : f32
                    %v242 = spirv.FAdd %v239, %v241 : f32
                    %v243 = spirv.Select %v17, %v242, %v239 : i1, f32
                    %v244 = spirv.FMul %v243, %scale_post : f32
                    %v245 = spirv.Select %v21, %v244, %v243 : i1, f32
                    %v246 = spirv.FMul %v245, %v224 : f32
                    %b_weight2 = spirv.mlir.addressof @weight2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v247 = spirv.AccessChain %b_weight2[%c0, %v229] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v248 = spirv.Load "StorageBuffer" %v247 : f32
                    %v249 = spirv.FMul %v246, %v248 : f32
                    %b_out2 = spirv.mlir.addressof @out2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
                    %v250 = spirv.AccessChain %b_out2[%c0, %v231] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    spirv.Store "StorageBuffer" %v250, %v249 : f32
                    spirv.Branch ^bb227
                  ^bb227:
                    %v251 = spirv.Load "Function" %iv : i32
                    %v252 = spirv.IAdd %v251, %cL : i32
                    spirv.Store "Function" %iv, %v252 : i32
                    spirv.Branch ^bb225
                  ^bb228:
                    spirv.mlir.merge
                  }
                spirv.Branch ^bb171
              ^bb170:
                spirv.Store "Function" %iv, %v10 : i32
                spirv.mlir.loop {
                  spirv.Branch ^bb253
                  ^bb253:
                  %v257 = spirv.Load "Function" %iv : i32
                  %v258 = spirv.ULessThan %v257, %dim : i32
                  spirv.BranchConditional %v258, ^bb254, ^bb256
                  ^bb254:
                    %v259 = spirv.IAdd %v39, %v257 : i32
                    %b_x = spirv.mlir.addressof @x : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v260 = spirv.AccessChain %b_x[%c0, %v259] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v261 = spirv.Load "StorageBuffer" %v260 : f32
                    %v262 = spirv.FMul %v261, %scale_pre : f32
                    %v263 = spirv.Select %v23, %v262, %v261 : i1, f32
                    %v264 = spirv.FMul %v263, %v168 : f32
                    %b_weight1 = spirv.mlir.addressof @weight1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v265 = spirv.AccessChain %b_weight1[%c0, %v257] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v266 = spirv.Load "StorageBuffer" %v265 : f32
                    %v267 = spirv.FMul %v264, %v266 : f32
                    %b_r = spirv.mlir.addressof @r : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
                    %v268 = spirv.AccessChain %b_r[%c0, %v259] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    %v269 = spirv.Load "StorageBuffer" %v268 : f32
                    %v270 = spirv.FAdd %v267, %v269 : f32
                    %v271 = spirv.Select %v17, %v270, %v267 : i1, f32
                    %v272 = spirv.FMul %v271, %scale_post : f32
                    %v273 = spirv.Select %v21, %v272, %v271 : i1, f32
                    %b_out1 = spirv.mlir.addressof @out1 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
                    %v274 = spirv.AccessChain %b_out1[%c0, %v259] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                    spirv.Store "StorageBuffer" %v274, %v273 : f32
                    spirv.mlir.selection {
                      spirv.BranchConditional %v25, ^bb275, ^bb276
                      ^bb275:
                        %v278 = spirv.FMul %v273, %scale_post : f32
                        %b_out2 = spirv.mlir.addressof @out2 : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
                        %v279 = spirv.AccessChain %b_out2[%c0, %v259] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
                        spirv.Store "StorageBuffer" %v279, %v278 : f32
                        spirv.Branch ^bb277
                      ^bb276:
                        spirv.Branch ^bb277
                      ^bb277:
                        spirv.mlir.merge
                      }
                    spirv.Branch ^bb255
                  ^bb255:
                    %v280 = spirv.Load "Function" %iv : i32
                    %v281 = spirv.IAdd %v280, %cL : i32
                    spirv.Store "Function" %iv, %v281 : i32
                    spirv.Branch ^bb253
                  ^bb256:
                    spirv.mlir.merge
                  }
                spirv.Branch ^bb171
              ^bb171:
                spirv.mlir.merge
              }
            spirv.Branch ^bb42
          ^bb42:
            spirv.mlir.merge
          }
        %v282 = spirv.IAdd %v37, %v12 : i32
        %v283 = spirv.ULessThan %v282, %n_rows : i32
        spirv.mlir.selection {
          spirv.BranchConditional %v283, ^bb284, ^bb285
          ^bb284:
            spirv.ControlBarrier <Workgroup>, <Workgroup>, <AcquireRelease|WorkgroupMemory>
            spirv.Branch ^bb286
          ^bb285:
            spirv.Branch ^bb286
          ^bb286:
            spirv.mlir.merge
          }
        spirv.Branch ^bb35
      ^bb35:
        %v287 = spirv.Load "Function" %rowv : i32
        %v288 = spirv.IAdd %v287, %v12 : i32
        spirv.Store "Function" %rowv, %v288 : i32
        spirv.Branch ^bb33
      ^bb36:
        spirv.mlir.merge
      }
    spirv.Return
  }
  spirv.EntryPoint "GLCompute" @main, @gl_NumWorkGroups, @gl_WorkGroupID, @gl_LocalInvocationID, @gl_SubgroupId, @gl_NumSubgroups, @gl_SubgroupLocalInvocationId
  spirv.ExecutionMode @main "LocalSize", @LS@, 1, 1
}
)SBSPV";

constexpr const char *kAddResidualTemplate = R"SBSPV(spirv.module Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {
  spirv.GlobalVariable @pc : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], i32 [12])>, PushConstant>
  spirv.GlobalVariable @a bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
  spirv.GlobalVariable @b bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
  spirv.GlobalVariable @outv bind(0, 2) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
  spirv.GlobalVariable @gl_NumWorkGroups built_in("NumWorkgroups") : !spirv.ptr<vector<3xi32>, Input>
  spirv.GlobalVariable @gl_GlobalInvocationID built_in("GlobalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
  spirv.func @main() -> () "None" {
    %c0 = spirv.Constant 0 : i32
    %c1 = spirv.Constant 1 : i32
    %cL = spirv.Constant @LS@ : i32
    %pcb = spirv.mlir.addressof @pc : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], i32 [12])>, PushConstant>
    %pcn_p = spirv.AccessChain %pcb[%c0] : !spirv.ptr<!spirv.struct<(i32 [0], i32 [4], i32 [8], i32 [12])>, PushConstant>, i32 -> !spirv.ptr<i32, PushConstant>
    %n = spirv.Load "PushConstant" %pcn_p : i32
    %wgb = spirv.mlir.addressof @gl_NumWorkGroups : !spirv.ptr<vector<3xi32>, Input>
    %wgx = spirv.AccessChain %wgb[%c0] : !spirv.ptr<vector<3xi32>, Input>, i32 -> !spirv.ptr<i32, Input>
    %nwg = spirv.Load "Input" %wgx : i32
    %stride = spirv.IMul %nwg, %cL : i32
    %gib = spirv.mlir.addressof @gl_GlobalInvocationID : !spirv.ptr<vector<3xi32>, Input>
    %gix = spirv.AccessChain %gib[%c0] : !spirv.ptr<vector<3xi32>, Input>, i32 -> !spirv.ptr<i32, Input>
    %gid = spirv.Load "Input" %gix : i32
    %iv = spirv.Variable init(%c0) : !spirv.ptr<i32, Function>
    spirv.Store "Function" %iv, %gid : i32
    spirv.mlir.loop {
      spirv.Branch ^bb1
      ^bb1:
      %v5 = spirv.Load "Function" %iv : i32
      %v6 = spirv.ULessThan %v5, %n : i32
      spirv.BranchConditional %v6, ^bb2, ^bb4
      ^bb2:
        %b_a = spirv.mlir.addressof @a : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
        %v7 = spirv.AccessChain %b_a[%c0, %v5] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %v8 = spirv.Load "StorageBuffer" %v7 : f32
        %b_b = spirv.mlir.addressof @b : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
        %v9 = spirv.AccessChain %b_b[%c0, %v5] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %v10 = spirv.Load "StorageBuffer" %v9 : f32
        %v11 = spirv.FAdd %v8, %v10 : f32
        %bo = spirv.mlir.addressof @outv : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
        %v12 = spirv.AccessChain %bo[%c0, %v5] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %v12, %v11 : f32
        spirv.Branch ^bb3
      ^bb3:
        %v13 = spirv.Load "Function" %iv : i32
        %v14 = spirv.IAdd %v13, %stride : i32
        spirv.Store "Function" %iv, %v14 : i32
        spirv.Branch ^bb1
      ^bb4:
        spirv.mlir.merge
      }
    spirv.Return
  }
  spirv.EntryPoint "GLCompute" @main, @gl_NumWorkGroups, @gl_GlobalInvocationID
  spirv.ExecutionMode @main "LocalSize", @LS@, 1, 1
}
)SBSPV";

constexpr const char *kScaleMulTemplate = R"SBSPV(spirv.module Logical GLSL450 requires #spirv.vce<v1.3, [Shader], []> {
  spirv.GlobalVariable @pc : !spirv.ptr<!spirv.struct<(i32 [0], f32 [4], i32 [8], i32 [12])>, PushConstant>
  spirv.GlobalVariable @a bind(0, 0) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
  spirv.GlobalVariable @outv bind(0, 1) : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
  spirv.GlobalVariable @gl_NumWorkGroups built_in("NumWorkgroups") : !spirv.ptr<vector<3xi32>, Input>
  spirv.GlobalVariable @gl_GlobalInvocationID built_in("GlobalInvocationId") : !spirv.ptr<vector<3xi32>, Input>
  spirv.func @main() -> () "None" {
    %c0 = spirv.Constant 0 : i32
    %c1 = spirv.Constant 1 : i32
    %cL = spirv.Constant @LS@ : i32
    %cf1 = spirv.Constant 1.0 : f32
    %pcb = spirv.mlir.addressof @pc : !spirv.ptr<!spirv.struct<(i32 [0], f32 [4], i32 [8], i32 [12])>, PushConstant>
    %pcn_p = spirv.AccessChain %pcb[%c0] : !spirv.ptr<!spirv.struct<(i32 [0], f32 [4], i32 [8], i32 [12])>, PushConstant>, i32 -> !spirv.ptr<i32, PushConstant>
    %n = spirv.Load "PushConstant" %pcn_p : i32
    %cm1 = spirv.Constant 1 : i32
    %pcs_p = spirv.AccessChain %pcb[%cm1] : !spirv.ptr<!spirv.struct<(i32 [0], f32 [4], i32 [8], i32 [12])>, PushConstant>, i32 -> !spirv.ptr<f32, PushConstant>
    %scale = spirv.Load "PushConstant" %pcs_p : f32
    %wgb = spirv.mlir.addressof @gl_NumWorkGroups : !spirv.ptr<vector<3xi32>, Input>
    %wgx = spirv.AccessChain %wgb[%c0] : !spirv.ptr<vector<3xi32>, Input>, i32 -> !spirv.ptr<i32, Input>
    %nwg = spirv.Load "Input" %wgx : i32
    %stride = spirv.IMul %nwg, %cL : i32
    %gib = spirv.mlir.addressof @gl_GlobalInvocationID : !spirv.ptr<vector<3xi32>, Input>
    %gix = spirv.AccessChain %gib[%c0] : !spirv.ptr<vector<3xi32>, Input>, i32 -> !spirv.ptr<i32, Input>
    %gid = spirv.Load "Input" %gix : i32
    %iv = spirv.Variable init(%c0) : !spirv.ptr<i32, Function>
    spirv.Store "Function" %iv, %gid : i32
    spirv.mlir.loop {
      spirv.Branch ^bb1
      ^bb1:
      %v5 = spirv.Load "Function" %iv : i32
      %v6 = spirv.ULessThan %v5, %n : i32
      spirv.BranchConditional %v6, ^bb2, ^bb4
      ^bb2:
        %b_a = spirv.mlir.addressof @a : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>
        %v7 = spirv.AccessChain %b_a[%c0, %v5] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonWritable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        %v8 = spirv.Load "StorageBuffer" %v7 : f32
        %v9 = spirv.FMul %v8, %scale : f32
        %bo = spirv.mlir.addressof @outv : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>
        %v10 = spirv.AccessChain %bo[%c0, %v5] : !spirv.ptr<!spirv.struct<(!spirv.rtarray<f32, stride=4>[0, NonReadable])>, StorageBuffer>, i32, i32 -> !spirv.ptr<f32, StorageBuffer>
        spirv.Store "StorageBuffer" %v10, %v9 : f32
        spirv.Branch ^bb3
      ^bb3:
        %v11 = spirv.Load "Function" %iv : i32
        %v12 = spirv.IAdd %v11, %stride : i32
        spirv.Store "Function" %iv, %v12 : i32
        spirv.Branch ^bb1
      ^bb4:
        spirv.mlir.merge
      }
    spirv.Return
  }
  spirv.EntryPoint "GLCompute" @main, @gl_NumWorkGroups, @gl_GlobalInvocationID
  spirv.ExecutionMode @main "LocalSize", @LS@, 1, 1
}
)SBSPV";

const char *template_for(SpirvGlueKind kind) {
  switch (kind) {
    case SpirvGlueKind::SiluMul: return kSiluMulTemplate;
    case SpirvGlueKind::GeluMul: return kGeluMulTemplate;
    case SpirvGlueKind::RmsNormAdd: return kRmsNormAddTemplate;
    case SpirvGlueKind::AddResidual: return kAddResidualTemplate;
    case SpirvGlueKind::ScaleMul: return kScaleMulTemplate;
  }
  return nullptr;
}

std::string substitute_local_size(const char *tmpl, uint32_t local_size_x) {
  const std::string needle = "@LS@";
  const std::string repl = std::to_string(local_size_x);
  std::string out;
  std::string_view in(tmpl);
  size_t pos = 0;
  while (true) {
    const size_t hit = in.find(needle, pos);
    if (hit == std::string_view::npos) break;
    out.append(in.substr(pos, hit - pos));
    out.append(repl);
    pos = hit + needle.size();
  }
  out.append(in.substr(pos));
  return out;
}

std::optional<std::vector<uint32_t>> serialize_spirv_module(
    mlir::ModuleOp module, mlir::MLIRContext &context, std::string_view what) {
  mlir::spirv::ModuleOp spv;
  module->walk([&](mlir::spirv::ModuleOp op) {
    spv = op;
    return mlir::WalkResult::interrupt();
  });
  if (!spv) {
    std::fprintf(stderr, "spirv codegen: the %s module has no spirv.module\n",
                 std::string(what).c_str());
    return std::nullopt;
  }
  llvm::SmallVector<uint32_t, 4096> binary;
  std::string diagnostics;
  mlir::ScopedDiagnosticHandler capture(
      &context, [&](mlir::Diagnostic &diag) {
        llvm::raw_string_ostream os(diagnostics);
        diag.print(os);
        os << '\n';
        return mlir::success();
      });
  const mlir::spirv::SerializationOptions options;
  if (mlir::failed(mlir::spirv::serialize(spv, binary, options))) {
    std::fprintf(stderr,
                 "spirv codegen: serializing the %s module failed\n%s",
                 std::string(what).c_str(), diagnostics.c_str());
    return std::nullopt;
  }
  return std::vector<uint32_t>(binary.begin(), binary.end());
}

} // namespace

std::optional<std::vector<uint32_t>> generate_glue_spirv(
    SpirvGlueKind kind, uint32_t local_size_x) {
  if (local_size_x == 0 || local_size_x > 1024) {
    std::fprintf(stderr,
                 "spirv codegen: local_size_x %u out of range (1..1024)\n",
                 local_size_x);
    return std::nullopt;
  }
  const char *tmpl = template_for(kind);
  if (!tmpl) return std::nullopt;
  const std::string text = substitute_local_size(tmpl, local_size_x);

  mlir::DialectRegistry registry;
  registry.insert<mlir::spirv::SPIRVDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();

  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!module) {
    std::fprintf(stderr, "spirv codegen: the glue module did not parse\n");
    return std::nullopt;
  }
  return serialize_spirv_module(*module, context, "glue");
}

std::optional<std::vector<uint32_t>> lower_gpu_module_to_spirv(
    std::string_view mlir_text, std::string_view what) {
  const std::string text(mlir_text);
  const std::string name(what);

  mlir::DialectRegistry registry;
  registry.insert<mlir::arith::ArithDialect, mlir::cf::ControlFlowDialect,
                  mlir::func::FuncDialect, mlir::gpu::GPUDialect,
                  mlir::index::IndexDialect, mlir::math::MathDialect,
                  mlir::memref::MemRefDialect, mlir::scf::SCFDialect,
                  mlir::spirv::SPIRVDialect, mlir::vector::VectorDialect>();
  mlir::MLIRContext context(registry, mlir::MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();

  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!module) {
    std::fprintf(stderr, "spirv codegen: the %s module did not parse\n",
                 name.c_str());
    return std::nullopt;
  }

  mlir::PassManager pm(&context);
  // Mirrors mlir-opt's:
  //   builtin.module(convert-gpu-to-spirv,
  //                  spirv.module(spirv-lower-abi-attrs, spirv-update-vce))
  pm.addPass(mlir::createConvertGPUToSPIRVPass());
  pm.addNestedPass<mlir::spirv::ModuleOp>(
      mlir::spirv::createSPIRVLowerABIAttributesPass());
  pm.addNestedPass<mlir::spirv::ModuleOp>(
      mlir::spirv::createSPIRVUpdateVCEPass());

  std::string diagnostics;
  mlir::ScopedDiagnosticHandler capture(
      &context, [&](mlir::Diagnostic &diag) {
        llvm::raw_string_ostream os(diagnostics);
        diag.print(os);
        os << '\n';
        return mlir::success();
      });
  if (mlir::failed(pm.run(*module))) {
    std::fprintf(stderr, "spirv codegen: lowering the %s module failed\n%s",
                 name.c_str(), diagnostics.c_str());
    return std::nullopt;
  }
  return serialize_spirv_module(*module, context, what);
}

std::string spirv_glue_codegen_version() {
  // spirv-glue1: direct dialect glue kernels (5 kernels, baked local size).
  return std::string("llvm-") + LLVM_VERSION_STRING + "-spirv-glue1";
}

} // namespace sonicboom::compiler
