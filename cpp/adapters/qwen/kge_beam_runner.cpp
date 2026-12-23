#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include "aclnn_matmul.h"
#include "backend.hpp"
#include "progressive_adapter.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <vector>
using i64=int64_t; using u64=uint64_t;
static i64 ns(){timespec t{};clock_gettime(CLOCK_MONOTONIC,&t);return i64(t.tv_sec)*1000000000LL+t.tv_nsec;}
static void chk(int r,const char* w){if(r)throw std::runtime_error(std::string(w)+" ret="+std::to_string(r));}
static float bf2f(uint16_t b){uint32_t u=uint32_t(b)<<16;float f;memcpy(&f,&u,4);return f;}
struct Branch{int node;std::vector<int> pref;};
struct Work{int Q,H,V,S;std::vector<uint16_t> hid,w,ref;std::unordered_map<int,std::vector<std::pair<int,int>>> adj;std::vector<Branch> br;};
static std::vector<uint16_t> rd16(const std::string&p,size_t n){std::ifstream f(p,std::ios::binary);if(!f)throw std::runtime_error("open "+p);std::vector<uint16_t>v(n);f.read((char*)v.data(),n*2);if(!f)throw std::runtime_error("read "+p);return v;}
int main(int argc,char**argv){
  std::string dir="/mnt/workspace/models/onerec_beam_workload", mode="relation", out;
  std::string backend_flag="auto", dump_backend_plan, artifact_cache_dir, precision="bf16";
  size_t backend_budget_bytes=0, backend_reuse_count=1; bool backend_warm_cache=false;
  int iters=4, threads=8, repeat=1;
  for(int i=1;i<argc;i++){std::string a=argv[i];auto nx=[&]()->const char*{if(i+1>=argc)std::exit(2);return argv[++i];};
    if(a=="--workload-dir")dir=nx(); else if(a=="--mode")mode=nx(); else if(a=="--iters")iters=atoi(nx());
    else if(a=="--planner-threads")threads=atoi(nx()); else if(a=="--repeat")repeat=atoi(nx()); else if(a=="--json-out")out=nx();
    else if(a=="--backend")backend_flag=nx(); else if(a=="--dump-backend-plan")dump_backend_plan=nx();
    else if(a=="--artifact-cache-dir")artifact_cache_dir=nx();
    else if(a=="--backend-budget-bytes")backend_budget_bytes=std::stoull(nx());
    else if(a=="--backend-reuse-count")backend_reuse_count=std::stoull(nx());
    else if(a=="--backend-warm-cache")backend_warm_cache=true;
    else if(a=="--precision")precision=nx();}
  try{
    aclInit(nullptr); aclrtSetDevice(0);
    Work w; w.Q=256; w.H=2048; w.V=176384; w.S=4;
    std::ifstream mf(dir+"/meta.json"); (void)mf;
    w.hid=rd16(dir+"/hidden.bin",size_t(w.Q)*w.H);
    w.w=rd16(dir+"/weight.bin",size_t(w.H)*w.V);
    w.ref=rd16(dir+"/ref.bin",size_t(w.S)*w.V);
    const bool fp32 = (precision == "fp32");
    if (precision != "bf16" && precision != "fp32") throw std::invalid_argument("--precision must be bf16|fp32");
    auto to_f32 = [](const std::vector<uint16_t>& v){ std::vector<float> f; f.reserve(v.size()); for(auto b:v) f.push_back(bf2f(b)); return f; };
    std::vector<float> hid_f, w_f, ref_f;
    if (fp32) { hid_f=to_f32(w.hid); w_f=to_f32(w.w); ref_f=to_f32(w.ref); }
    const size_t elem = fp32 ? 4 : 2;
    const aclDataType dt = fp32 ? ACL_FLOAT : ACL_BF16;
    std::ifstream ef(dir+"/trie_edges.txt"); int p,t,c;
    while(ef>>p>>t>>c) w.adj[p].push_back({t,c});
    std::ifstream bf(dir+"/branches.txt"); int q; 
    while(bf>>q>>p){Branch b;b.node=p;int v;std::string rest;std::getline(bf,rest);std::istringstream is(rest);while(is>>v)b.pref.push_back(v);w.br.push_back(b);}
    if((int)w.br.size()!=w.Q) throw std::runtime_error("branches count");
    if (backend_flag != "auto" && backend_flag != "aclnn" && backend_flag != "ge")
      throw std::invalid_argument("--backend must be auto|aclnn|ge");
    kge::backend::Registry backend_registry;
    kge::backend::Request breq;
    breq.preferred = backend_flag == "aclnn" ? kge::backend::Kind::Aclnn : kge::backend::Kind::GE;
    breq.op = "matmul"; breq.dtype = "bf16";
    breq.rows = static_cast<size_t>(w.Q); breq.cols = static_cast<size_t>(w.H);
    breq.needs_async = true; breq.wants_graph_cache = true;
    kge::backend::BackendCostModel bcm;
    bcm.reuse_count = backend_reuse_count;
    kge::backend::Kind chosen_kind = kge::backend::Kind::Aclnn;
    std::string backend_reason;
    double backend_cost_ns = 0.0;
    if (backend_flag == "auto") {
      auto ch = kge::backend::choose_backend(backend_registry, breq, bcm, backend_warm_cache);
      if (!ch.ok) throw std::runtime_error("backend capability error: " + ch.reason);
      chosen_kind = ch.kind; backend_reason = ch.reason; backend_cost_ns = ch.estimated_ns;
    } else {
      kge::backend::Kind pk = backend_flag == "aclnn" ? kge::backend::Kind::Aclnn : kge::backend::Kind::GE;
      std::string why;
      if (!backend_registry.supports(pk, breq, &why))
        throw std::runtime_error("backend capability error: " + why);
      chosen_kind = pk; backend_reason = std::string("forced_") + kge::backend::kind_name(pk);
      backend_cost_ns = kge::backend::estimate_backend_ns(pk, bcm, backend_warm_cache);
    }
    const std::string backend_name = kge::backend::kind_name(chosen_kind);
    struct BSel { kge::backend::Kind chosen; } bsel{chosen_kind};
    kge::backend::BackendPlan backend_plan;
    backend_plan.backend = bsel.chosen; backend_plan.version = 1;
    uint64_t plan_hash = 1469598103934665603ULL;
    auto mixp = [&](uint64_t v) { plan_hash ^= v + 0x9e3779b97f4a7c15ULL + (plan_hash << 6) + (plan_hash >> 2); };
    mixp(w.Q); mixp(w.H); mixp(w.V); mixp(w.br.size()); mixp(w.adj.size());
    for (const auto& br : w.br) { mixp(br.pref.size()); for (int t : br.pref) mixp(static_cast<uint64_t>(t)); }
    backend_plan.plan_fingerprint = plan_hash;
    backend_plan.schedule_fingerprint = plan_hash ^ static_cast<uint64_t>(w.Q);
    for (size_t bi = 0; bi < w.br.size(); ++bi) {
      kge::backend::BackendPlanCommand c;
      c.group_index = bi; c.slot = bi & 1; c.expert = -1; c.rows = 1; c.op = "beam_lm_head";
      backend_plan.commands.push_back(c);
    }
    auto progressive_plan = kge::progressive::beam_scenario_from_branches(w.Q, w.H, w.V);
    kge::progressive::ProgressiveRewriteStats progressive_rw;
    kge::progressive::rewrite_progressive_groups(progressive_plan, &progressive_rw);
    size_t progressive_prims = 0, progressive_groups = 0;
    bool progressive_ok = kge::progressive::verify_and_count(
        progressive_plan, &progressive_prims, &progressive_groups);
    uint64_t progressive_fp = kge::progressive::scenario_fingerprint(progressive_plan);
    std::string backend_plan_json = kge::backend::backend_plan_to_json(backend_plan);
    if (backend_plan_json.size() >= 2) {
      backend_plan_json.pop_back();
      backend_plan_json += ",\"progressive_plan_verified\":" + std::to_string(progressive_ok ? 1 : 0)
          + ",\"progressive_plan_fingerprint\":" + std::to_string(progressive_fp) + "}";
    }
    kge::backend::ArtifactKey inproc_key;
    inproc_key.backend = bsel.chosen; inproc_key.route_version = 1; inproc_key.kv_version = 1;
    inproc_key.plan_hash = plan_hash; inproc_key.config_hash = plan_hash ^ static_cast<uint64_t>(w.Q);
    inproc_key.data_ptr = 0; inproc_key.data_bytes = static_cast<uint64_t>(w.Q) * static_cast<uint64_t>(w.H) * 2;
    inproc_key.rows = static_cast<uint64_t>(w.Q); inproc_key.cols = static_cast<uint64_t>(w.H);
    kge::backend::ArtifactCache<std::string> artifact_cache(true, 8, 0);
    std::string cached_plan;
    const bool inproc_hit = artifact_cache.get(inproc_key, cached_plan);
    if (!inproc_hit) artifact_cache.put(inproc_key, backend_plan_json, backend_plan_json.size());
    bool backend_plan_cache_hit = false;
    if (!artifact_cache_dir.empty()) {
      kge::backend::ArtifactKey akey;
      akey.backend = bsel.chosen; akey.route_version = 1; akey.kv_version = 1;
      akey.plan_hash = plan_hash; akey.config_hash = plan_hash ^ static_cast<uint64_t>(w.Q);
      akey.data_ptr = 0; akey.data_bytes = static_cast<uint64_t>(w.Q) * static_cast<uint64_t>(w.H) * 2;
      akey.rows = static_cast<uint64_t>(w.Q); akey.cols = static_cast<uint64_t>(w.H);
      kge::backend::DiskArtifactCache cache(artifact_cache_dir);
      std::string cached;
      if (cache.get(akey, cached)) backend_plan_cache_hit = true;
      else cache.put(akey, backend_plan_json);
    }
    const size_t backend_artifact_bytes = backend_plan_json.size();
    auto backend_budget = kge::backend::check_backend_budget(
        backend_budget_bytes, backend_plan.commands.size() * sizeof(kge::backend::BackendPlanCommand),
        backend_artifact_bytes);
    if (!backend_budget.within_budget) throw std::runtime_error("backend artifact budget exceeded");
    if (!dump_backend_plan.empty()) {
      std::ofstream bf(dump_backend_plan);
      if (!bf) throw std::runtime_error("cannot open backend plan path");
      if (dump_backend_plan.size() >= 4 &&
          dump_backend_plan.compare(dump_backend_plan.size() - 4, 4, ".dot") == 0)
        bf << kge::backend::backend_plan_to_dot(backend_plan);
      else
        bf << backend_plan_json << "\n";
    }
    aclrtStream stream; chk(aclrtCreateStream(&stream),"create stream");
    void *dh,*dw,*dout[2]; u64 ws0=0; aclTensor *th,*tw,*to[2]; aclOpExecutor* ex0=nullptr;
    chk(aclrtMalloc(&dh,w.hid.size()*elem,ACL_MEM_MALLOC_HUGE_FIRST),"malloc h");
    chk(aclrtMemcpy(dh,w.hid.size()*elem,(fp32?static_cast<const void*>(hid_f.data()):static_cast<const void*>(w.hid.data())),w.hid.size()*elem,ACL_MEMCPY_HOST_TO_DEVICE),"copy h");
    chk(aclrtMalloc(&dw,w.w.size()*elem,ACL_MEM_MALLOC_HUGE_FIRST),"malloc w");
    chk(aclrtMemcpy(dw,w.w.size()*elem,(fp32?static_cast<const void*>(w_f.data()):static_cast<const void*>(w.w.data())),w.w.size()*elem,ACL_MEMCPY_HOST_TO_DEVICE),"copy w");
    auto mk=[&](void*ptr,i64 r,i64 cc){int64_t sh[2]={r,cc};int64_t st[2]={cc,1};return aclCreateTensor(sh,2,dt,st,0,ACL_FORMAT_ND,sh,2,ptr);};
    th=mk(dh,w.Q,w.H); tw=mk(dw,w.H,w.V);
    for(int s=0;s<2;s++){
      chk(aclrtMalloc(&dout[s],size_t(w.Q)*w.V*elem,ACL_MEM_MALLOC_HUGE_FIRST),"malloc out");
      to[s]=mk(dout[s],w.Q,w.V);
    }
    // planning function
    auto plan_one=[&](int i)->std::pair<int,u64>{
      const Branch& b=w.br[i]; int node=0;
      for(int tok:b.pref){auto it=w.adj.find(node);int nxt=-1;if(it!=w.adj.end())for(auto&e:it->second)if(e.first==tok){nxt=e.second;break;}if(nxt<0)throw std::runtime_error("bad trie prefix");node=nxt;}
      auto it=w.adj.find(node); auto* ch=(it==w.adj.end()?nullptr:&it->second);
      std::vector<int> allowed;
      u64 acc=0;
      if(ch){
        allowed.reserve(ch->size());
        for(auto& e:*ch) allowed.push_back(e.first);
        std::sort(allowed.begin(), allowed.end());
        for(int tok : allowed)
          acc=(acc*1000003ULL+u64(tok)+u64(node)*131)%((1ULL<<61)-1);
      }
      return {int(allowed.size()),acc};};
    auto run_plan=[&](bool parallel)->double{
      auto t0=ns(); std::vector<std::pair<int,u64>> res(w.Q);
      if(!parallel || w.Q < 2048){for(int i=0;i<w.Q;i++)res[i]=plan_one(i);}
      else{std::vector<std::thread> ts;for(int t=0;t<threads;t++)ts.emplace_back([&,t](){for(int i=t;i<w.Q;i+=threads)res[i]=plan_one(i);});for(auto&x:ts)x.join();}
      auto t1=ns(); (void)res; return double(t1-t0)/1e6;};
    // warmup graph
    void* dwws=nullptr; u64 wscap=0;
    for(int it=0;it<iters;it++){
      int slot=it&1; aclOpExecutor* ex=nullptr; u64 ws=0;
      chk(aclnnMatmulGetWorkspaceSize(th,tw,to[slot],0,&ws,&ex),"ws");
      if(ws>wscap){if(dwws)aclrtFree(dwws);chk(aclrtMalloc(&dwws,ws,ACL_MEM_MALLOC_HUGE_FIRST),"malloc ws");wscap=ws;}
      chk(aclnnMatmul(ws?dwws:nullptr,ws,ex,stream),"mm");
    }
    aclrtSynchronizeStream(stream);
    std::ostringstream js; js<<"[\n";
    for(int rep=0;rep<repeat;rep++){
      double plan_tot=0, launch_tot=0; i64 t0=ns(); void* dws=nullptr; u64 cap=0;
      for(int it=0;it<iters;it++){
        // plan phase
        plan_tot+=run_plan(mode=="relation");
        int slot=it&1; i64 s0=ns(); aclOpExecutor* ex=nullptr; u64 ws=0;
        chk(aclnnMatmulGetWorkspaceSize(th,tw,to[slot],0,&ws,&ex),"ws");
        if(ws>cap){if(dws)aclrtFree(dws);chk(aclrtMalloc(&dws,ws,ACL_MEM_MALLOC_HUGE_FIRST),"malloc ws");cap=ws;}
        chk(aclnnMatmul(ws?dws:nullptr,ws,ex,stream),"mm");
        launch_tot+=double(ns()-s0)/1e6;
      }
      i64 w0=ns(); chk(aclrtSynchronizeStream(stream),"sync"); i64 w1=ns();
      int last=(iters-1)&1; std::vector<uint16_t> hout(size_t(w.S)*w.V); std::vector<float> hout_f;
      size_t outb=size_t(w.S)*w.V*elem;
      if(fp32){ hout_f.resize(size_t(w.S)*w.V); chk(aclrtMemcpy(hout_f.data(),outb,dout[last],outb,ACL_MEMCPY_DEVICE_TO_HOST),"d2h"); }
      else chk(aclrtMemcpy(hout.data(),outb,dout[last],outb,ACL_MEMCPY_DEVICE_TO_HOST),"d2h");
      double maxerr=0; int bad=0;
      for(size_t i=0;i<size_t(w.S)*w.V;i++){
        double gv=fp32?hout_f[i]:bf2f(hout[i]);
        double ev=fp32?ref_f[i]:bf2f(w.ref[i]);
        double e=std::abs(gv-ev); if(e>maxerr)maxerr=e; if(e>0.05)bad++;}
      double e2e=double(w1-t0)/1e6;
      double host=plan_tot+launch_tot;
      js<<"  {\"repeat\":"<<rep<<",\"mode\":\""<<mode<<"\",\"iters\":"<<iters<<",\"branches\":"<<w.Q
        <<",\"plan_total_ms\":"<<plan_tot<<",\"launch_total_ms\":"<<launch_tot
        <<",\"host_span_ms\":"<<host<<",\"sync_wait_ms\":"<<double(w1-w0)/1e6
        <<",\"e2e_ms\":"<<e2e<<",\"max_abs_err\":"<<maxerr<<",\"bad\":"<<bad
        <<",\"precision\":\""<<precision<<"\""
        <<",\"progressive_plan_verified\":"<<(progressive_ok?1:0)
        <<",\"progressive_primitives\":"<<progressive_prims
        <<",\"progressive_groups\":"<<progressive_groups
        <<",\"progressive_rewritten_groups\":"<<progressive_rw.groups_after
        <<",\"progressive_fused_pairs\":"<<progressive_rw.fused_pairs
        <<",\"progressive_plan_fingerprint\":"<<progressive_fp
        <<",\"backend\":\""<<backend_name<<"\",\"backend_reason\":\""<<backend_reason<<"\""
        <<",\"backend_cost_ns\":"<<backend_cost_ns
        <<",\"backend_plan_commands\":"<<backend_plan.commands.size()
        <<",\"backend_plan_cache_hit\":"<<(backend_plan_cache_hit?1:0)
        <<",\"backend_budget_ok\":"<<(backend_budget.within_budget?1:0)
        <<",\"backend_artifact_bytes\":"<<backend_artifact_bytes
        <<",\"artifact_cache_enabled\":1"
        <<",\"artifact_cache_hits\":"<<artifact_cache.stats().hits
        <<",\"artifact_cache_misses\":"<<artifact_cache.stats().misses
        <<",\"artifact_cache_invalidations\":"<<artifact_cache.stats().invalidations
        <<",\"artifact_cache_entries\":"<<artifact_cache.stats().entries
        <<",\"artifact_cache_bytes\":"<<artifact_cache.stats().bytes<<"}";
      if(rep+1<repeat)js<<",\n";
      std::cout<<"RUN rep="<<rep<<" mode="<<mode<<" iters="<<iters<<" host_span_ms="<<host
               <<" plan_total_ms="<<plan_tot<<" sync_ms="<<double(w1-w0)/1e6
               <<" e2e_ms="<<e2e<<" max_abs_err="<<maxerr<<" bad="<<bad<<"\n";
    }
    js<<"\n]\n"; if(!out.empty()){std::ofstream f(out);f<<js.str();}
    aclFinalize(); std::_Exit(0);
  }catch(const std::exception&e){std::cerr<<"ERR "<<e.what()<<"\n";aclFinalize();return 1;}
}
