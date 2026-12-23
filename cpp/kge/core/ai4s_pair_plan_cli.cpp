#include "progressive_adapter.hpp"
#include <iostream>
#include <sstream>
int main(int argc, char** argv) {
  std::string lengths_s, strategy="individual";
  for (int i=1;i<argc;i++) {
    std::string a=argv[i];
    auto nx=[&]()->const char*{ return (i+1<argc)?argv[++i]:""; };
    if(a=="--lengths") lengths_s=nx(); else if(a=="--strategy") strategy=nx();
  }
  try {
    std::vector<int64_t> lens; std::stringstream ss(lengths_s); std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) lens.push_back(std::stoll(tok));
    auto r = kge::progressive::build_pair_scenario_from_lengths(lens, strategy, 16, 8);
    std::cout << "{\"formal_pair_plan_verified\":" << (r.verified?1:0)
              << ",\"strategy\":\"" << strategy << "\""
              << ",\"instances\":" << r.plan.instances.size()
              << ",\"primitives\":" << r.primitives
              << ",\"groups\":" << r.groups << "}\n";
  } catch (const std::exception& e) { std::cerr << "ERROR: " << e.what() << "\n"; return 1; }
  return 0;
}
