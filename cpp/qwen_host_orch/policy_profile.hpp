#pragma once
#include <cctype>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace kge::policy {

using ProfileMap = std::unordered_map<std::string, std::string>;

inline std::string trim(std::string s) {
  size_t b = 0, e = s.size();
  while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
  return s.substr(b, e - b);
}

inline ProfileMap load_profile(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open policy profile: " + path);
  ProfileMap m;
  std::string line;
  size_t lineno = 0;
  while (std::getline(f, line)) {
    ++lineno;
    auto hash = line.find('#');
    if (hash != std::string::npos) line.erase(hash);
    line = trim(line);
    if (line.empty()) continue;
    auto eq = line.find('=');
    if (eq == std::string::npos) throw std::runtime_error("bad policy line " + path + ":" + std::to_string(lineno));
    auto k = trim(line.substr(0, eq));
    auto v = trim(line.substr(eq + 1));
    if (k.empty() || v.empty()) throw std::runtime_error("empty policy key/value");
    m[k] = v;
  }
  return m;
}

inline std::string get_str(const ProfileMap& m, const std::string& k, const std::string& d) {
  auto it = m.find(k); return it == m.end() ? d : it->second;
}
inline long long get_i64(const ProfileMap& m, const std::string& k, long long d) {
  auto it = m.find(k); return it == m.end() ? d : std::stoll(it->second);
}
inline unsigned long long get_u64(const ProfileMap& m, const std::string& k, unsigned long long d) {
  auto it = m.find(k); return it == m.end() ? d : std::stoull(it->second);
}
inline double get_f64(const ProfileMap& m, const std::string& k, double d) {
  auto it = m.find(k); return it == m.end() ? d : std::stod(it->second);
}
inline bool get_bool(const ProfileMap& m, const std::string& k, bool d) {
  auto it = m.find(k);
  if (it == m.end()) return d;
  const auto& v = it->second;
  if (v == "1" || v == "true" || v == "on" || v == "yes") return true;
  if (v == "0" || v == "false" || v == "off" || v == "no") return false;
  throw std::runtime_error("bad bool for policy key " + k + ": " + v);
}

}  // namespace kge::policy
