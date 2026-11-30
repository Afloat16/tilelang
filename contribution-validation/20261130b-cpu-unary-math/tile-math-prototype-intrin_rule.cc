/*!
 * \file cpu/codegen/intrin_rule_c.cc
 * \brief Math intrinsic rules for CPU C code generation.
 */
#include <tvm/tirx/op.h>
#include <tvm/tirx/op_attr_types.h>

#include "target/intrin_rule.h"

namespace tvm {
namespace codegen {
namespace intrin {
using tirx::FLowerIntrinsic;

struct CPUMath {
  std::string operator()(DataType dtype, std::string name) const {
    if (!dtype.is_float() ||
        (dtype.bits() != 16 && dtype.bits() != 32 && dtype.bits() != 64)) {
      return "";
    }
    if (dtype.is_vector()) {
      return "tl::" + name;
    }
    if (dtype.bits() == 16) {
      return "half_float::" + name;
    }
    return FloatSuffix()(dtype, name);
  }
};

TVM_REGISTER_OP("tirx.exp")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.exp2")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.erf")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.log")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.log2")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.log10")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.log1p")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.tanh")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.tan")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.trunc")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.atan")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.atanh")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.cos")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.acos")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.cosh")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.acosh")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.sin")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.asin")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.sinh")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.asinh")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.sqrt")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.floor")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.ceil")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.round")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

TVM_REGISTER_OP("tirx.nearbyint")
    .set_attr<FLowerIntrinsic>("c.FLowerIntrinsic",
                               DispatchPureExtern<CPUMath>);

} // namespace intrin
} // namespace codegen
} // namespace tvm
