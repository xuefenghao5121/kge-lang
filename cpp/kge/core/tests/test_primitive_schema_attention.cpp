#include "progressive_relation.hpp"
#include <iostream>
int main() {
  using namespace kge::progressive;
  auto mk = [](uint64_t id, OpKind op, const std::string& role,
               const std::map<std::string,std::string>& attrs) {
    PrimitiveRelation r; r.id=id; r.module_instance_id=1; r.template_type="TriangleAttention";
    r.layer=id; r.op=op; r.role=role; r.dtype=1; r.layout=0; r.shape={1,59,59,16};
    r.writes={1}; r.attrs=attrs; r.input_roles={"x"}; return r;
  };
  auto score = mk(1, OpKind::BatchMatMul, "qk_matmul", {});
  auto mask = mk(2, OpKind::MaskedSoftmax, "attn_softmax", {{"axis","-1"},{"mask_fill","-1e30"}});
  auto add = mk(3, OpKind::Add, "residual", {});
  auto reshape = mk(4, OpKind::Reshape, "head_reshape", {{"shape","B,N,heads,d"}});
  auto transpose = mk(5, OpKind::Transpose, "head_transpose", {{"dims","0,2,1,3"}});
  for (auto& r : {score, mask, add, reshape, transpose}) {
    auto v = validate_primitive_relation(r);
    if (!v.ok) { std::cerr << v.reason << "\n"; return 1; }
  }
  PrimitiveRelation bad = mask; bad.attrs.erase("mask_fill");
  if (validate_primitive_relation(bad).ok) return 2;
  PrimitiveRelation g1=add, g2=add; g2.id=10; g2.writes={2}; g2.attrs={{"axis","-1"}};
  if (can_group_primitives(g1,g2).ok) return 3; // attrs mismatch must reject
  std::cout << "PASS primitive attention schema: ops=Softmax/MaskedSoftmax/Add/Reshape/Transpose/BatchMatMul attrs_checked=1\n";
  return 0;
}
