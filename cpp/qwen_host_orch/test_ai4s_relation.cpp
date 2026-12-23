#include "ai4s_relation.hpp"
#include <iostream>
int main(){
  using namespace kge::ai4s;
  GraphNeighborRelation g; g.id=1; g.op="gno_channel_mlp"; g.weight_storage=1;
  g.K=4; g.N=16; g.points=8; g.queries=4; g.feature_dim=3; g.batch=2;
  g.neighbors_index={0,1,2,3,4,5,6,7}; g.row_splits={0,2,4,6,8}; g.reducer="sum";
  if(!validate_graph_relation(g).ok) return 1;
  GraphNeighborRelation g2=g; g2.id=2; g2.neighbors_index={1,2,3,4,5,6,7,0};
  if(!can_fuse_graph_relations(g,g2).ok) return 2;
  g2.weight_storage=9; if(can_fuse_graph_relations(g,g2).ok) return 3;
  PairModuleRelation p; p.id=1; p.module="triangle_multiplicative_update"; p.weight_storage=1;
  p.c_z=16; p.c_hidden=8; p.nres=32; p.batch=1; p.write_ids={1};
  if(!validate_pair_relation(p).ok) return 4;
  PairModuleRelation p2=p; p2.id=2; p2.write_ids={2}; p2.nres=40;
  if(can_fuse_pair_relations(p,p2).ok) return 5; // no padding contract -> illegal
  p2.padding_equivalent=true; p.padding_equivalent=true;
  if(!can_fuse_pair_relations(p,p2).ok) return 6;
  std::cout<<"PASS ai4s relation schema/contract verifier\n";
  return 0;
}
