#pragma once
// ScenarioPlan JSON contract v1 (header-only, C++17, no third-party dependencies).
// Canonical serialization is single-line JSON with object keys sorted by byte
// order and Python ensure_ascii=True-compatible string escaping. The content
// fingerprint is FNV-1a 64 over the canonical JSON of the hash core
// (everything except source / fingerprints / timing_ms /
// progressive_plan_verified), matching Python
// json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).
#include "progressive_relation.hpp"
#include "plan_cache.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace kge::progressive::plan_json {

constexpr int kSchemaVersion = 1;

// planner / builder side metadata that is not part of ScenarioPlan itself.
struct PlanJsonMeta {
  std::string module;
  std::string strategy;
  std::map<std::string, int64_t> module_params;
  std::vector<int64_t> residue_lengths;
  std::string source_tool;
  int source_tool_version = 1;
  std::map<std::string, double> timing_ms;  // informational, not in hash core
};

struct PlanJsonLoadResult {
  ScenarioPlan plan;
  PlanJsonMeta meta;
  uint64_t legacy_fingerprint = 0;
  std::string content_fingerprint;
  bool verified = false;
};

inline const char* op_to_name(OpKind k) {
  switch (k) {
    case OpKind::MatMul: return "MatMul";
    case OpKind::Silu: return "Silu";
    case OpKind::Mul: return "Mul";
    case OpKind::Cat: return "Cat";
    case OpKind::Gather: return "Gather";
    case OpKind::SegmentReduce: return "SegmentReduce";
    case OpKind::ScatterAdd: return "ScatterAdd";
    case OpKind::LayerNorm: return "LayerNorm";
    case OpKind::Elementwise: return "Elementwise";
    case OpKind::Softmax: return "Softmax";
    case OpKind::MaskedSoftmax: return "MaskedSoftmax";
    case OpKind::Add: return "Add";
    case OpKind::Reshape: return "Reshape";
    case OpKind::Transpose: return "Transpose";
    case OpKind::BatchMatMul: return "BatchMatMul";
  }
  return nullptr;
}

inline bool op_from_name(const std::string& s, OpKind* out) {
  static const OpKind kinds[] = {
      OpKind::MatMul, OpKind::Silu, OpKind::Mul, OpKind::Cat, OpKind::Gather,
      OpKind::SegmentReduce, OpKind::ScatterAdd, OpKind::LayerNorm,
      OpKind::Elementwise, OpKind::Softmax, OpKind::MaskedSoftmax, OpKind::Add,
      OpKind::Reshape, OpKind::Transpose, OpKind::BatchMatMul};
  for (OpKind k : kinds) {
    const char* name = op_to_name(k);
    if (name && s == name) {
      if (out) *out = k;
      return true;
    }
  }
  return false;
}

namespace detail {

inline std::string join_path(const std::string& base, const std::string& key) {
  if (base.empty()) return key;
  return base + "." + key;
}

inline std::string index_path(const std::string& base, size_t i) {
  return base + "[" + std::to_string(i) + "]";
}

[[noreturn]] inline void fail(const std::string& path, const std::string& msg) {
  throw std::invalid_argument((path.empty() ? std::string("$") : path) + ": " + msg);
}

inline uint32_t decode_utf8(const std::string& s, size_t pos, size_t& len) {
  if (pos >= s.size()) throw std::invalid_argument("invalid UTF-8 sequence");
  unsigned char c = static_cast<unsigned char>(s[pos]);
  if (c < 0x80) {
    len = 1;
    return c;
  }
  size_t want = 0;
  uint32_t cp = 0;
  uint32_t min_cp = 0;
  if ((c & 0xE0) == 0xC0) { want = 2; cp = c & 0x1F; min_cp = 0x80; }
  else if ((c & 0xF0) == 0xE0) { want = 3; cp = c & 0x0F; min_cp = 0x800; }
  else if ((c & 0xF8) == 0xF0) { want = 4; cp = c & 0x07; min_cp = 0x10000; }
  else throw std::invalid_argument("invalid UTF-8 sequence");
  if (pos + want > s.size()) throw std::invalid_argument("invalid UTF-8 sequence");
  for (size_t i = 1; i < want; ++i) {
    unsigned char cc = static_cast<unsigned char>(s[pos + i]);
    if ((cc & 0xC0) != 0x80) throw std::invalid_argument("invalid UTF-8 sequence");
    cp = (cp << 6) | (cc & 0x3F);
  }
  if (cp < min_cp || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
    throw std::invalid_argument("invalid UTF-8 sequence");
  len = want;
  return cp;
}

inline void append_utf8(std::string& out, uint32_t cp) {
  if (cp <= 0x7F) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

inline void append_u_escape(std::string& out, uint32_t cp) {
  static const char* hex = "0123456789abcdef";
  out += "\\u";
  out.push_back(hex[(cp >> 12) & 0xF]);
  out.push_back(hex[(cp >> 8) & 0xF]);
  out.push_back(hex[(cp >> 4) & 0xF]);
  out.push_back(hex[cp & 0xF]);
}

inline std::string escape_json_string(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
      ++i;
      switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
          if (c < 0x20 || c == 0x7F) append_u_escape(out, c);
          else out.push_back(static_cast<char>(c));
      }
    } else {
      size_t len = 0;
      uint32_t cp = decode_utf8(s, i, len);
      i += len;
      if (cp <= 0xFFFF) {
        append_u_escape(out, cp);
      } else {
        uint32_t t = cp - 0x10000;
        append_u_escape(out, 0xD800 + (t >> 10));
        append_u_escape(out, 0xDC00 + (t & 0x3FF));
      }
    }
  }
  out.push_back('"');
  return out;
}

struct JsonValue {
  enum class Type { Null, Bool, Int, Float, String, Array, Object };
  Type type = Type::Null;
  bool b = false;
  std::string s;  // Int: canonical decimal digits; Float: lexeme; String: UTF-8
  std::vector<JsonValue> arr;
  std::map<std::string, JsonValue> obj;
};

inline JsonValue make_null() {
  return JsonValue{};
}

inline JsonValue make_bool(bool b) {
  JsonValue v;
  v.type = JsonValue::Type::Bool;
  v.b = b;
  return v;
}

inline JsonValue make_int(int64_t x) {
  JsonValue v;
  v.type = JsonValue::Type::Int;
  v.s = std::to_string(x);
  return v;
}

inline JsonValue make_uint(uint64_t x) {
  JsonValue v;
  v.type = JsonValue::Type::Int;
  v.s = std::to_string(x);
  return v;
}

inline JsonValue make_float(double x) {
  if (!std::isfinite(x)) throw std::invalid_argument("non-finite float in plan json");
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss.precision(17);
  oss << x;
  std::string text = oss.str();
  if (text.find_first_of(".eE") == std::string::npos) text += ".0";
  JsonValue v;
  v.type = JsonValue::Type::Float;
  v.s = text;
  return v;
}

inline JsonValue make_string(const std::string& s) {
  JsonValue v;
  v.type = JsonValue::Type::String;
  v.s = s;
  return v;
}

inline JsonValue make_array() {
  JsonValue v;
  v.type = JsonValue::Type::Array;
  return v;
}

inline JsonValue make_object() {
  JsonValue v;
  v.type = JsonValue::Type::Object;
  return v;
}

inline void serialize_value(const JsonValue& v, std::string& out) {
  switch (v.type) {
    case JsonValue::Type::Null:
      out += "null";
      break;
    case JsonValue::Type::Bool:
      out += (v.b ? "true" : "false");
      break;
    case JsonValue::Type::Int:
    case JsonValue::Type::Float:
      out += v.s;
      break;
    case JsonValue::Type::String:
      out += escape_json_string(v.s);
      break;
    case JsonValue::Type::Array: {
      out.push_back('[');
      for (size_t i = 0; i < v.arr.size(); ++i) {
        if (i) out.push_back(',');
        serialize_value(v.arr[i], out);
      }
      out.push_back(']');
      break;
    }
    case JsonValue::Type::Object: {
      out.push_back('{');
      bool first = true;
      for (const auto& kv : v.obj) {
        if (!first) out.push_back(',');
        first = false;
        out += escape_json_string(kv.first);
        out.push_back(':');
        serialize_value(kv.second, out);
      }
      out.push_back('}');
      break;
    }
  }
}

inline std::string serialize_to_string(const JsonValue& v) {
  std::string out;
  serialize_value(v, out);
  return out;
}

inline void check_core_value(const JsonValue& v, const std::string& path) {
  switch (v.type) {
    case JsonValue::Type::Null:
      fail(path, "null is not allowed in the content hash core");
      break;
    case JsonValue::Type::Float:
      fail(path, "floating-point number is not allowed in the content hash core");
      break;
    case JsonValue::Type::Int:
    case JsonValue::Type::Bool:
    case JsonValue::Type::String:
      break;
    case JsonValue::Type::Array:
      for (size_t i = 0; i < v.arr.size(); ++i)
        check_core_value(v.arr[i], index_path(path, i));
      break;
    case JsonValue::Type::Object:
      for (const auto& kv : v.obj)
        check_core_value(kv.second, join_path(path, kv.first));
      break;
  }
}

class Parser {
 public:
  explicit Parser(const std::string& text) : text_(text) {}

  JsonValue parse() {
    skip_ws();
    if (pos_ >= text_.size()) fail("", "unexpected end of input");
    JsonValue v = parse_value("");
    skip_ws();
    if (pos_ != text_.size()) fail("", "trailing characters after JSON value");
    return v;
  }

 private:
  void skip_ws() {
    while (pos_ < text_.size()) {
      char c = text_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++pos_;
      else break;
    }
  }

  uint32_t parse_hex4(const std::string& path) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      if (pos_ >= text_.size()) fail(path, "unterminated unicode escape");
      char c = text_[pos_++];
      int d = -1;
      if (c >= '0' && c <= '9') d = c - '0';
      else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
      if (d < 0) fail(path, "invalid unicode escape");
      v = (v << 4) | static_cast<uint32_t>(d);
    }
    return v;
  }

  std::string parse_string(const std::string& path) {
    if (pos_ >= text_.size() || text_[pos_] != '"') fail(path, "expected string");
    ++pos_;
    std::string out;
    while (true) {
      if (pos_ >= text_.size()) fail(path, "unterminated string");
      unsigned char c = static_cast<unsigned char>(text_[pos_]);
      if (c == '"') {
        ++pos_;
        break;
      }
      if (c == '\\') {
        ++pos_;
        if (pos_ >= text_.size()) fail(path, "unterminated string escape");
        char e = text_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            uint32_t u1 = parse_hex4(path);
            if (u1 >= 0xD800 && u1 <= 0xDBFF) {
              if (pos_ + 2 > text_.size() || text_[pos_] != '\\' ||
                  text_[pos_ + 1] != 'u')
                fail(path, "invalid unicode surrogate pair");
              pos_ += 2;
              uint32_t u2 = parse_hex4(path);
              if (u2 < 0xDC00 || u2 > 0xDFFF)
                fail(path, "invalid unicode surrogate pair");
              uint32_t cp = 0x10000 + ((u1 - 0xD800) << 10) + (u2 - 0xDC00);
              append_utf8(out, cp);
            } else if (u1 >= 0xDC00 && u1 <= 0xDFFF) {
              fail(path, "invalid lone low surrogate");
            } else {
              append_utf8(out, u1);
            }
            break;
          }
          default:
            fail(path, "invalid string escape");
        }
      } else if (c < 0x20) {
        fail(path, "unescaped control character in string");
      } else if (c < 0x80) {
        out.push_back(static_cast<char>(c));
        ++pos_;
      } else {
        size_t len = 0;
        try {
          decode_utf8(text_, pos_, len);
        } catch (const std::invalid_argument&) {
          fail(path, "invalid UTF-8 in string");
        }
        out.append(text_, pos_, len);
        pos_ += len;
      }
    }
    return out;
  }

  JsonValue parse_number(const std::string& path) {
    size_t start = pos_;
    if (pos_ < text_.size() && text_[pos_] == '-') ++pos_;
    if (pos_ >= text_.size()) fail(path, "invalid number");
    if (text_[pos_] == '0') {
      ++pos_;
      if (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9')
        fail(path, "leading zero in number");
    } else if (text_[pos_] >= '1' && text_[pos_] <= '9') {
      ++pos_;
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    } else {
      fail(path, "invalid number");
    }
    bool is_float = false;
    if (pos_ < text_.size() && text_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9')
        fail(path, "invalid number fraction");
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    }
    if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
      if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9')
        fail(path, "invalid number exponent");
      while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') ++pos_;
    }
    std::string raw = text_.substr(start, pos_ - start);
    JsonValue v;
    if (is_float) {
      v.type = JsonValue::Type::Float;
      v.s = raw;
    } else {
      if (raw == "-0") raw = "0";
      v.type = JsonValue::Type::Int;
      v.s = raw;
    }
    return v;
  }

  void expect_literal(const std::string& lit, const std::string& path) {
    if (pos_ + lit.size() > text_.size() ||
        text_.compare(pos_, lit.size(), lit) != 0)
      fail(path, "invalid literal");
    pos_ += lit.size();
  }

  JsonValue parse_object(const std::string& path) {
    ++depth_;
    if (depth_ > kMaxDepth)
      fail(path, "maximum JSON nesting depth (" + std::to_string(kMaxDepth) +
                     ") exceeded");
    struct DepthPop {
      size_t& d;
      explicit DepthPop(size_t& x) : d(x) {}
      ~DepthPop() { --d; }
    } depth_pop(depth_);
    JsonValue obj = make_object();
    ++pos_;  // '{'
    skip_ws();
    if (pos_ < text_.size() && text_[pos_] == '}') {
      ++pos_;
      return obj;
    }
    while (true) {
      skip_ws();
      if (pos_ >= text_.size()) fail(path, "unterminated object");
      if (text_[pos_] == '}') fail(path, "trailing comma in object");
      if (text_[pos_] != '"') fail(path, "expected object key string");
      std::string key = parse_string(path);
      std::string child = join_path(path, key);
      if (obj.obj.count(key)) fail(child, "duplicate key");
      skip_ws();
      if (pos_ >= text_.size() || text_[pos_] != ':') fail(child, "expected ':'");
      ++pos_;
      JsonValue val = parse_value(child);
      obj.obj.emplace(key, std::move(val));
      skip_ws();
      if (pos_ >= text_.size()) fail(path, "unterminated object");
      char c = text_[pos_++];
      if (c == '}') break;
      if (c != ',') fail(path, "expected ',' or '}'");
      skip_ws();
      if (pos_ < text_.size() && text_[pos_] == '}')
        fail(path, "trailing comma in object");
    }
    return obj;
  }

  JsonValue parse_array(const std::string& path) {
    ++depth_;
    if (depth_ > kMaxDepth)
      fail(path, "maximum JSON nesting depth (" + std::to_string(kMaxDepth) +
                     ") exceeded");
    struct DepthPop {
      size_t& d;
      explicit DepthPop(size_t& x) : d(x) {}
      ~DepthPop() { --d; }
    } depth_pop(depth_);
    JsonValue arr = make_array();
    ++pos_;  // '['
    skip_ws();
    if (pos_ < text_.size() && text_[pos_] == ']') {
      ++pos_;
      return arr;
    }
    size_t idx = 0;
    while (true) {
      skip_ws();
      if (pos_ >= text_.size()) fail(path, "unterminated array");
      if (text_[pos_] == ']') fail(path, "trailing comma in array");
      std::string child = index_path(path, idx);
      arr.arr.push_back(parse_value(child));
      ++idx;
      skip_ws();
      if (pos_ >= text_.size()) fail(path, "unterminated array");
      char c = text_[pos_++];
      if (c == ']') break;
      if (c != ',') fail(path, "expected ',' or ']'");
      skip_ws();
      if (pos_ < text_.size() && text_[pos_] == ']')
        fail(path, "trailing comma in array");
    }
    return arr;
  }

  JsonValue parse_value(const std::string& path) {
    skip_ws();
    if (pos_ >= text_.size()) fail(path, "unexpected end of input");
    char c = text_[pos_];
    if (c == '{') return parse_object(path);
    if (c == '[') return parse_array(path);
    if (c == '"') return make_string(parse_string(path));
    if (c == 't') {
      expect_literal("true", path);
      return make_bool(true);
    }
    if (c == 'f') {
      expect_literal("false", path);
      return make_bool(false);
    }
    if (c == 'n') {
      expect_literal("null", path);
      return make_null();
    }
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number(path);
    if (c == '/') fail(path, "comments are not allowed");
    if (c == 'N' || c == 'I')
      fail(path, "non-finite number literals are not allowed");
    fail(path, std::string("unexpected character '") + c + "'");
  }

  const std::string& text_;
  size_t pos_ = 0;
  size_t depth_ = 0;
  static constexpr size_t kMaxDepth = 256;
};

inline const JsonValue& require_member(const JsonValue& obj, const std::string& key,
                                       const std::string& path) {
  if (obj.type != JsonValue::Type::Object) fail(path, "expected object");
  auto it = obj.obj.find(key);
  std::string child = join_path(path, key);
  if (it == obj.obj.end()) fail(child, "missing required field");
  return it->second;
}

inline const JsonValue& expect_object(const JsonValue& v, const std::string& path) {
  if (v.type != JsonValue::Type::Object) fail(path, "expected object");
  return v;
}

inline const JsonValue& expect_array(const JsonValue& v, const std::string& path) {
  if (v.type != JsonValue::Type::Array) fail(path, "expected array");
  return v;
}

inline std::string expect_string(const JsonValue& v, const std::string& path) {
  if (v.type != JsonValue::Type::String) fail(path, "expected string");
  return v.s;
}

inline bool expect_bool(const JsonValue& v, const std::string& path) {
  if (v.type != JsonValue::Type::Bool) fail(path, "expected boolean");
  return v.b;
}

inline int64_t expect_int(const JsonValue& v, const std::string& path) {
  if (v.type != JsonValue::Type::Int) {
    if (v.type == JsonValue::Type::Float)
      fail(path, "expected integer, got floating-point number");
    fail(path, "expected integer");
  }
  errno = 0;
  char* end = nullptr;
  long long x = std::strtoll(v.s.c_str(), &end, 10);
  if (errno == ERANGE || end == nullptr || *end != '\0')
    fail(path, "integer out of int64 range");
  return static_cast<int64_t>(x);
}

inline uint64_t expect_uint(const JsonValue& v, const std::string& path) {
  if (v.type != JsonValue::Type::Int) {
    if (v.type == JsonValue::Type::Float)
      fail(path, "expected integer, got floating-point number");
    fail(path, "expected integer");
  }
  if (!v.s.empty() && v.s[0] == '-') fail(path, "expected non-negative integer");
  errno = 0;
  char* end = nullptr;
  unsigned long long x = std::strtoull(v.s.c_str(), &end, 10);
  if (errno == ERANGE || end == nullptr || *end != '\0')
    fail(path, "integer out of uint64 range");
  return static_cast<uint64_t>(x);
}

inline size_t expect_size(const JsonValue& v, const std::string& path) {
  if (v.type != JsonValue::Type::Int) {
    if (v.type == JsonValue::Type::Float)
      fail(path, "expected integer, got floating-point number");
    fail(path, "expected integer");
  }
  if (!v.s.empty() && v.s[0] == '-') fail(path, "expected non-negative integer");
  uint64_t x = expect_uint(v, path);
  if (x > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
    fail(path, "integer out of size_t range");
  return static_cast<size_t>(x);
}

inline std::vector<int64_t> expect_int_array(const JsonValue& v, const std::string& path) {
  if (v.type != JsonValue::Type::Array) fail(path, "expected array");
  std::vector<int64_t> out;
  out.reserve(v.arr.size());
  for (size_t i = 0; i < v.arr.size(); ++i)
    out.push_back(expect_int(v.arr[i], index_path(path, i)));
  return out;
}

inline std::vector<std::string> expect_string_array(const JsonValue& v,
                                                    const std::string& path) {
  if (v.type != JsonValue::Type::Array) fail(path, "expected array");
  std::vector<std::string> out;
  out.reserve(v.arr.size());
  for (size_t i = 0; i < v.arr.size(); ++i)
    out.push_back(expect_string(v.arr[i], index_path(path, i)));
  return out;
}

inline uint64_t legacy_scenario_fingerprint_impl(const ScenarioPlan& sp) {
  uint64_t h = 1469598103934665603ULL;
  auto mix = [&](uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  };
  for (const auto& in : sp.instances) {
    mix(in.id);
    mix(in.weight_storage);
    mix(static_cast<uint64_t>(in.shape.size()));
    for (int64_t x : in.shape) mix(static_cast<uint64_t>(x));
    for (uint64_t w : in.write_ids) mix(w);
  }
  for (const auto& p : sp.primitives) {
    mix(p.id);
    mix(static_cast<uint64_t>(p.op));
    mix(p.weight_storage);
    for (uint64_t w : p.writes) mix(w);
    for (uint64_t d : p.deps) mix(d);
  }
  for (const auto& g : sp.groups) {
    mix(g.id);
    for (uint64_t id : g.primitive_ids) mix(id);
  }
  return h;
}

inline std::vector<std::string> derive_template_inputs(const ScenarioPlan& sp) {
  std::set<std::string> produced;
  for (const auto& p : sp.primitives)
    if (!p.output.empty()) produced.insert(p.output);
  std::vector<std::string> out;
  std::set<std::string> seen;
  for (const auto& p : sp.primitives) {
    for (const auto& nm : p.input_roles) {
      if (produced.count(nm)) continue;
      if (seen.insert(nm).second) out.push_back(nm);
    }
  }
  return out;
}

inline std::vector<std::string> derive_template_outputs(const ScenarioPlan& sp) {
  std::set<std::string> consumed;
  for (const auto& p : sp.primitives) {
    size_t n = std::min(p.deps.size(), p.input_roles.size());
    for (size_t i = 0; i < n; ++i) consumed.insert(p.input_roles[i]);
  }
  std::vector<std::string> out;
  std::set<std::string> seen;
  for (const auto& p : sp.primitives) {
    if (p.output.empty() || consumed.count(p.output)) continue;
    if (seen.insert(p.output).second) out.push_back(p.output);
  }
  return out;
}

inline std::vector<std::string> derive_weight_bindings(const ScenarioPlan& sp) {
  std::vector<std::string> out;
  std::set<std::string> seen;
  for (const auto& p : sp.primitives) {
    if (p.weight_binding.empty()) continue;
    if (seen.insert(p.weight_binding).second) out.push_back(p.weight_binding);
  }
  return out;
}

inline JsonValue string_array_json(const std::vector<std::string>& items) {
  JsonValue arr = make_array();
  for (const auto& s : items) arr.arr.push_back(make_string(s));
  return arr;
}

inline JsonValue contract_json(const ContractDescriptor& c) {
  JsonValue obj = make_object();
  obj.obj["contract"] = make_string(c.contract);
  obj.obj["impact"] = make_string(c.impact);
  obj.obj["observation"] = make_string(c.observation);
  obj.obj["verified"] = make_bool(c.verified);
  return obj;
}

inline void set_timing_nested(JsonValue& obj, const std::vector<std::string>& parts,
                              size_t idx, double value) {
  const std::string& key = parts[idx];
  if (idx + 1 == parts.size()) {
    if (obj.obj.count(key))
      throw std::invalid_argument("timing_ms." + key + ": conflicting timing key");
    obj.obj.emplace(key, make_float(value));
    return;
  }
  auto it = obj.obj.find(key);
  if (it == obj.obj.end()) {
    JsonValue child = make_object();
    it = obj.obj.emplace(key, std::move(child)).first;
  }
  if (it->second.type != JsonValue::Type::Object)
    throw std::invalid_argument("timing_ms." + key + ": conflicting timing key");
  set_timing_nested(it->second, parts, idx + 1, value);
}

inline JsonValue timing_json(const std::map<std::string, double>& timing) {
  JsonValue obj = make_object();
  for (const auto& kv : timing) {
    if (kv.first.empty())
      throw std::invalid_argument("timing_ms: empty timing key");
    if (!std::isfinite(kv.second))
      throw std::invalid_argument("timing_ms." + kv.first + ": non-finite timing value");
    std::vector<std::string> parts;
    size_t start = 0;
    while (true) {
      size_t dot = kv.first.find('.', start);
      if (dot == std::string::npos) {
        parts.push_back(kv.first.substr(start));
        break;
      }
      parts.push_back(kv.first.substr(start, dot - start));
      start = dot + 1;
    }
    set_timing_nested(obj, parts, 0, kv.second);
  }
  return obj;
}

inline std::string choose_module(const ScenarioPlan& sp, const PlanJsonMeta& meta) {
  if (!meta.module.empty()) return meta.module;
  if (!sp.instances.empty() && !sp.instances[0].template_type.empty())
    return sp.instances[0].template_type;
  if (!sp.primitives.empty() && !sp.primitives[0].template_type.empty())
    return sp.primitives[0].template_type;
  throw std::invalid_argument("module: missing module name");
}

inline JsonValue make_core_object(const ScenarioPlan& sp, const PlanJsonMeta& meta,
                                  const ContractResult& verify) {
  const std::string module = choose_module(sp, meta);

  std::map<uint64_t, size_t> instance_index;
  for (size_t i = 0; i < sp.instances.size(); ++i) {
    if (!instance_index.emplace(sp.instances[i].id, i).second)
      fail(index_path("instances", i) + ".id",
           "duplicate instance id " + std::to_string(sp.instances[i].id));
  }
  std::map<uint64_t, size_t> primitive_index;
  for (size_t i = 0; i < sp.primitives.size(); ++i) {
    if (!primitive_index.emplace(sp.primitives[i].id, i).second)
      fail(index_path("primitives", i) + ".id",
           "duplicate primitive id " + std::to_string(sp.primitives[i].id));
  }

  JsonValue root = make_object();
  root.obj["schema_version"] = make_int(kSchemaVersion);
  root.obj["kind"] = make_string("kge.scenario_plan");
  root.obj["module"] = make_string(module);
  root.obj["strategy"] = make_string(meta.strategy);

  JsonValue module_params = make_object();
  for (const auto& kv : meta.module_params)
    module_params.obj[kv.first] = make_int(kv.second);
  root.obj["module_params"] = std::move(module_params);

  JsonValue tmpl = make_object();
  tmpl.obj["type"] = make_string(module);
  tmpl.obj["version"] = make_string("1");
  tmpl.obj["inputs"] = string_array_json(derive_template_inputs(sp));
  tmpl.obj["outputs"] = string_array_json(derive_template_outputs(sp));
  tmpl.obj["weight_bindings"] = string_array_json(derive_weight_bindings(sp));
  root.obj["template"] = std::move(tmpl);

  std::vector<int64_t> residue_lengths = meta.residue_lengths;
  if (residue_lengths.empty() && !sp.instances.empty()) {
    for (const auto& in : sp.instances) {
      int64_t rl = in.shape.size() > 1 ? in.shape[1] : 0;
      residue_lengths.push_back(rl);
    }
  }
  if (residue_lengths.size() != sp.instances.size())
    fail("requests", "residue_lengths size does not align with instances");
  JsonValue requests = make_array();
  for (size_t i = 0; i < sp.instances.size(); ++i) {
    JsonValue req = make_object();
    req.obj["instance_id"] = make_uint(sp.instances[i].id);
    req.obj["residue_length"] = make_int(residue_lengths[i]);
    requests.arr.push_back(std::move(req));
  }
  root.obj["requests"] = std::move(requests);

  JsonValue instances = make_array();
  for (const auto& in : sp.instances) {
    JsonValue o = make_object();
    o.obj["id"] = make_uint(in.id);
    o.obj["template_type"] = make_string(in.template_type);
    o.obj["weight_storage"] = make_uint(in.weight_storage);
    o.obj["dtype"] = make_int(in.dtype);
    o.obj["layout"] = make_int(in.layout);
    JsonValue shape = make_array();
    for (int64_t x : in.shape) shape.arr.push_back(make_int(x));
    o.obj["shape"] = std::move(shape);
    JsonValue writes = make_array();
    for (uint64_t w : in.write_ids) writes.arr.push_back(make_uint(w));
    o.obj["write_ids"] = std::move(writes);
    o.obj["reducer"] = make_string(in.reducer);
    o.obj["padding_equivalent"] = make_bool(in.padding_equivalent);
    instances.arr.push_back(std::move(o));
  }
  root.obj["instances"] = std::move(instances);

  JsonValue primitives = make_array();
  for (size_t i = 0; i < sp.primitives.size(); ++i) {
    const auto& p = sp.primitives[i];
    const char* op_text = op_to_name(p.op);
    if (!op_text) fail(index_path("primitives", i) + ".op", "unknown op kind");
    auto inst_it = instance_index.find(p.module_instance_id);
    if (inst_it == instance_index.end())
      fail(index_path("primitives", i) + ".instance",
           "unknown module_instance_id " + std::to_string(p.module_instance_id));
    JsonValue o = make_object();
    o.obj["id"] = make_uint(p.id);
    o.obj["instance"] = make_uint(inst_it->second);
    o.obj["layer"] = make_uint(p.layer);
    o.obj["op"] = make_string(op_text);
    o.obj["role"] = make_string(p.role);
    o.obj["output"] = make_string(p.output);
    o.obj["weight_binding"] = make_string(p.weight_binding);
    o.obj["weight_storage"] = make_uint(p.weight_storage);
    o.obj["dtype"] = make_int(p.dtype);
    o.obj["layout"] = make_int(p.layout);
    JsonValue shape = make_array();
    for (int64_t x : p.shape) shape.arr.push_back(make_int(x));
    o.obj["shape"] = std::move(shape);
    JsonValue writes = make_array();
    for (uint64_t w : p.writes) writes.arr.push_back(make_uint(w));
    o.obj["writes"] = std::move(writes);
    JsonValue deps = make_array();
    for (size_t j = 0; j < p.deps.size(); ++j) {
      auto it = primitive_index.find(p.deps[j]);
      if (it == primitive_index.end())
        fail(index_path("primitives", i) + ".deps[" + std::to_string(j) + "]",
             "unknown dependency id " + std::to_string(p.deps[j]));
      deps.arr.push_back(make_uint(it->second));
    }
    o.obj["deps"] = std::move(deps);
    o.obj["padding_equivalent"] = make_bool(p.padding_equivalent);
    o.obj["inputs"] = string_array_json(p.input_roles);
    JsonValue attrs = make_object();
    for (const auto& kv : p.attrs) attrs.obj[kv.first] = make_string(kv.second);
    o.obj["attrs"] = std::move(attrs);
    primitives.arr.push_back(std::move(o));
  }
  root.obj["primitives"] = std::move(primitives);

  JsonValue groups = make_array();
  for (size_t i = 0; i < sp.groups.size(); ++i) {
    const auto& g = sp.groups[i];
    JsonValue o = make_object();
    o.obj["id"] = make_uint(g.id);
    JsonValue ids = make_array();
    for (size_t k = 0; k < g.primitive_ids.size(); ++k) {
      auto it = primitive_index.find(g.primitive_ids[k]);
      if (it == primitive_index.end())
        fail(index_path("groups", i) + ".primitives[" + std::to_string(k) + "]",
             "unknown primitive id " + std::to_string(g.primitive_ids[k]));
      ids.arr.push_back(make_uint(it->second));
    }
    o.obj["primitives"] = std::move(ids);
    o.obj["group_key"] = make_string(g.group_key);
    o.obj["contract"] = contract_json(g.contract);
    groups.arr.push_back(std::move(o));
  }
  root.obj["groups"] = std::move(groups);

  root.obj["plan_contract"] = contract_json(sp.plan_contract);

  JsonValue verify_json = make_object();
  verify_json.obj["ok"] = make_bool(verify.ok);
  verify_json.obj["reason"] = make_string(verify.reason);
  root.obj["verify"] = std::move(verify_json);

  return root;
}

inline ContractDescriptor parse_contract(const JsonValue& v, const std::string& path) {
  expect_object(v, path);
  ContractDescriptor c;
  c.contract = expect_string(require_member(v, "contract", path),
                             join_path(path, "contract"));
  c.observation = expect_string(require_member(v, "observation", path),
                                join_path(path, "observation"));
  c.impact = expect_string(require_member(v, "impact", path),
                           join_path(path, "impact"));
  c.verified = expect_bool(require_member(v, "verified", path),
                           join_path(path, "verified"));
  return c;
}

inline void parse_timing_impl(const JsonValue& v, const std::string& rel_prefix,
                              const std::string& path,
                              std::map<std::string, double>& out) {
  expect_object(v, path);
  for (const auto& kv : v.obj) {
    std::string child = join_path(path, kv.first);
    std::string rel = rel_prefix.empty() ? kv.first : rel_prefix + "." + kv.first;
    const JsonValue& leaf = kv.second;
    if (leaf.type == JsonValue::Type::Object) {
      parse_timing_impl(leaf, rel, child, out);
    } else if (leaf.type == JsonValue::Type::Int ||
               leaf.type == JsonValue::Type::Float) {
      double d = 0.0;
      try {
        size_t consumed = 0;
        d = std::stod(leaf.s, &consumed);
        if (consumed != leaf.s.size()) throw std::invalid_argument("bad number");
      } catch (const std::exception&) {
        fail(child, "invalid timing number");
      }
      if (!std::isfinite(d)) fail(child, "non-finite timing number");
      out[rel] = d;
    } else {
      fail(child, "expected timing number or object");
    }
  }
}

struct RawPrimitive {
  uint64_t id = 0;
  size_t instance = 0;
  size_t layer = 0;
  OpKind op = OpKind::Elementwise;
  std::string role;
  std::string output;
  std::string weight_binding;
  uint64_t weight_storage = 0;
  int dtype = 1;
  int layout = 0;
  std::vector<int64_t> shape;
  std::vector<uint64_t> writes;
  std::vector<size_t> dep_indices;
  bool padding_equivalent = false;
  std::vector<std::string> inputs;
  std::map<std::string, std::string> attrs;
};

}  // namespace detail

inline uint64_t legacy_scenario_fingerprint(const ScenarioPlan& sp) {
  return detail::legacy_scenario_fingerprint_impl(sp);
}

inline std::string content_fingerprint(const ScenarioPlan& sp, const PlanJsonMeta& meta,
                                       const ContractResult& verify) {
  detail::JsonValue core = detail::make_core_object(sp, meta, verify);
  std::string text = detail::serialize_to_string(core);
  uint64_t h = kge::cache::fnv1a64(text.data(), text.size());
  return std::to_string(h);
}

inline std::string scenario_plan_to_json(const ScenarioPlan& sp, const PlanJsonMeta& meta,
                                         const ContractResult& verify) {
  detail::JsonValue root = detail::make_core_object(sp, meta, verify);
  std::string core_text = detail::serialize_to_string(root);
  uint64_t content_h = kge::cache::fnv1a64(core_text.data(), core_text.size());

  detail::JsonValue source = detail::make_object();
  source.obj["tool"] = detail::make_string(meta.source_tool);
  source.obj["tool_version"] = detail::make_int(meta.source_tool_version);
  source.obj["git_commit"] = detail::make_string("");
  root.obj["source"] = std::move(source);

  detail::JsonValue fingerprints = detail::make_object();
  fingerprints.obj["legacy_scenario"] =
      detail::make_uint(detail::legacy_scenario_fingerprint_impl(sp));
  fingerprints.obj["content"] = detail::make_string(std::to_string(content_h));
  root.obj["fingerprints"] = std::move(fingerprints);

  root.obj["progressive_plan_verified"] = detail::make_int(verify.ok ? 1 : 0);
  root.obj["timing_ms"] = detail::timing_json(meta.timing_ms);
  return detail::serialize_to_string(root);
}

inline PlanJsonLoadResult scenario_plan_from_json(const std::string& text) {
  using detail::JsonValue;
  detail::Parser parser(text);
  JsonValue root = parser.parse();
  if (root.type != JsonValue::Type::Object)
    detail::fail("", "top-level JSON value must be an object");

  int64_t schema_version =
      detail::expect_int(detail::require_member(root, "schema_version", ""),
                         "schema_version");
  if (schema_version != kSchemaVersion)
    detail::fail("schema_version",
                 "unsupported schema_version " + std::to_string(schema_version));

  std::string kind =
      detail::expect_string(detail::require_member(root, "kind", ""), "kind");
  if (kind != "kge.scenario_plan")
    detail::fail("kind", "expected 'kge.scenario_plan', got '" + kind + "'");

  std::string module =
      detail::expect_string(detail::require_member(root, "module", ""), "module");
  if (module.empty()) detail::fail("module", "module must not be empty");

  std::string strategy =
      detail::expect_string(detail::require_member(root, "strategy", ""), "strategy");
  if (strategy != "individual" && strategy != "grouped" && strategy != "padded")
    detail::fail("strategy", "unknown strategy '" + strategy + "'");

  std::set<std::string> template_input_set;
  std::map<std::string, int64_t> module_params;
  {
    const auto& mp = detail::expect_object(
        detail::require_member(root, "module_params", ""), "module_params");
    for (const auto& kv : mp.obj)
      module_params[kv.first] = detail::expect_int(
          kv.second, detail::join_path("module_params", kv.first));
    auto require_param = [&](const char* key) {
      if (!module_params.count(key))
        detail::fail(detail::join_path("module_params", key),
                     "missing required module parameter");
    };
    if (module == "OpenFoldTriangleAttention") {
      require_param("c_z");
      require_param("heads");
      require_param("head_dim");
    } else if (module == "EvoformerSmallStack" || module == "PairTransition" ||
               module == "TriangleMultiplicativeUpdate") {
      require_param("c_z");
      require_param("c_hidden");
    }
  }

  {
    const auto& tmpl = detail::expect_object(
        detail::require_member(root, "template", ""), "template");
    std::string ttype = detail::expect_string(
        detail::require_member(tmpl, "type", "template"), "template.type");
    if (ttype != module)
      detail::fail("template.type",
                   "template type '" + ttype + "' does not match module '" + module + "'");
    detail::expect_string(detail::require_member(tmpl, "version", "template"),
                          "template.version");
    std::vector<std::string> template_inputs = detail::expect_string_array(
        detail::require_member(tmpl, "inputs", "template"), "template.inputs");
    template_input_set.insert(template_inputs.begin(), template_inputs.end());
    detail::expect_string_array(detail::require_member(tmpl, "outputs", "template"),
                                "template.outputs");
    detail::expect_string_array(
        detail::require_member(tmpl, "weight_bindings", "template"),
        "template.weight_bindings");
  }

  std::string source_tool;
  int source_tool_version = 1;
  {
    const auto& src = detail::expect_object(
        detail::require_member(root, "source", ""), "source");
    source_tool = detail::expect_string(detail::require_member(src, "tool", "source"),
                                        "source.tool");
    int64_t tv = detail::expect_int(
        detail::require_member(src, "tool_version", "source"), "source.tool_version");
    if (tv < static_cast<int64_t>(std::numeric_limits<int>::min()) ||
        tv > static_cast<int64_t>(std::numeric_limits<int>::max()))
      detail::fail("source.tool_version", "out of int range");
    source_tool_version = static_cast<int>(tv);
    detail::expect_string(detail::require_member(src, "git_commit", "source"),
                          "source.git_commit");
  }

  std::map<std::string, double> timing_ms;
  {
    const auto& tm = detail::require_member(root, "timing_ms", "");
    detail::parse_timing_impl(tm, "", "timing_ms", timing_ms);
  }

  std::vector<RelationModuleInstance> instances;
  {
    const auto& arr =
        detail::expect_array(detail::require_member(root, "instances", ""), "instances");
    if (arr.arr.empty()) detail::fail("instances", "instances must not be empty");
    instances.reserve(arr.arr.size());
    std::set<uint64_t> seen_ids;
    for (size_t i = 0; i < arr.arr.size(); ++i) {
      std::string path = detail::index_path("instances", i);
      const auto& o = detail::expect_object(arr.arr[i], path);
      RelationModuleInstance in;
      in.id = detail::expect_uint(detail::require_member(o, "id", path),
                                  detail::join_path(path, "id"));
      if (in.id == 0) detail::fail(detail::join_path(path, "id"), "missing instance id");
      if (!seen_ids.insert(in.id).second)
        detail::fail(detail::join_path(path, "id"),
                     "duplicate instance id " + std::to_string(in.id));
      in.template_type =
          detail::expect_string(detail::require_member(o, "template_type", path),
                                detail::join_path(path, "template_type"));
      if (in.template_type != module)
        detail::fail(detail::join_path(path, "template_type"),
                     "template_type '" + in.template_type + "' does not match module '" +
                         module + "'");
      in.weight_storage =
          detail::expect_uint(detail::require_member(o, "weight_storage", path),
                              detail::join_path(path, "weight_storage"));
      int64_t dtype =
          detail::expect_int(detail::require_member(o, "dtype", path),
                             detail::join_path(path, "dtype"));
      int64_t layout =
          detail::expect_int(detail::require_member(o, "layout", path),
                             detail::join_path(path, "layout"));
      if (dtype != 1)
        detail::fail(detail::join_path(path, "dtype"), "unsupported dtype (expected 1)");
      if (layout != 0)
        detail::fail(detail::join_path(path, "layout"), "unsupported layout (expected 0)");
      in.dtype = static_cast<int>(dtype);
      in.layout = static_cast<int>(layout);
      in.shape = detail::expect_int_array(detail::require_member(o, "shape", path),
                                          detail::join_path(path, "shape"));
      if (in.shape.empty())
        detail::fail(detail::join_path(path, "shape"), "shape must not be empty");
      for (size_t k = 0; k < in.shape.size(); ++k) {
        if (in.shape[k] <= 0)
          detail::fail(detail::join_path(path, "shape") + "[" + std::to_string(k) + "]",
                       "shape dimensions must be positive");
      }
      const auto& wid_arr =
          detail::expect_array(detail::require_member(o, "write_ids", path),
                               detail::join_path(path, "write_ids"));
      if (wid_arr.arr.empty())
        detail::fail(detail::join_path(path, "write_ids"), "missing write ids");
      std::set<uint64_t> seen_w;
      for (size_t k = 0; k < wid_arr.arr.size(); ++k) {
        uint64_t w = detail::expect_uint(
            wid_arr.arr[k], detail::join_path(path, "write_ids") + "[" + std::to_string(k) + "]");
        if (!seen_w.insert(w).second)
          detail::fail(detail::join_path(path, "write_ids") + "[" + std::to_string(k) + "]",
                       "duplicate write id");
        in.write_ids.push_back(w);
      }
      in.reducer = detail::expect_string(detail::require_member(o, "reducer", path),
                                         detail::join_path(path, "reducer"));
      in.padding_equivalent =
          detail::expect_bool(detail::require_member(o, "padding_equivalent", path),
                              detail::join_path(path, "padding_equivalent"));
      instances.push_back(std::move(in));
    }
  }

  std::vector<int64_t> residue_lengths;
  {
    const auto& arr =
        detail::expect_array(detail::require_member(root, "requests", ""), "requests");
    if (arr.arr.size() != instances.size())
      detail::fail("requests", "requests must align with instances (requests=" +
                                   std::to_string(arr.arr.size()) +
                                   ", instances=" + std::to_string(instances.size()) + ")");
    residue_lengths.reserve(arr.arr.size());
    for (size_t i = 0; i < arr.arr.size(); ++i) {
      std::string path = detail::index_path("requests", i);
      const auto& o = detail::expect_object(arr.arr[i], path);
      uint64_t iid = detail::expect_uint(
          detail::require_member(o, "instance_id", path),
          detail::join_path(path, "instance_id"));
      if (iid != instances[i].id)
        detail::fail(detail::join_path(path, "instance_id"),
                     "expected instance_id " + std::to_string(instances[i].id));
      int64_t rl = detail::expect_int(
          detail::require_member(o, "residue_length", path),
          detail::join_path(path, "residue_length"));
      if (rl <= 0)
        detail::fail(detail::join_path(path, "residue_length"),
                     "residue_length must be positive");
      residue_lengths.push_back(rl);
    }
  }

  std::vector<detail::RawPrimitive> raw;
  {
    const auto& arr =
        detail::expect_array(detail::require_member(root, "primitives", ""), "primitives");
    if (arr.arr.empty()) detail::fail("primitives", "empty primitive set");
    raw.reserve(arr.arr.size());
    std::set<uint64_t> seen_ids;
    for (size_t i = 0; i < arr.arr.size(); ++i) {
      std::string path = detail::index_path("primitives", i);
      const auto& o = detail::expect_object(arr.arr[i], path);
      detail::RawPrimitive r;
      r.id = detail::expect_uint(detail::require_member(o, "id", path),
                                 detail::join_path(path, "id"));
      if (!seen_ids.insert(r.id).second)
        detail::fail(detail::join_path(path, "id"),
                     "duplicate primitive id " + std::to_string(r.id));
      r.instance = detail::expect_size(detail::require_member(o, "instance", path),
                                       detail::join_path(path, "instance"));
      if (r.instance >= instances.size())
        detail::fail(detail::join_path(path, "instance"), "out of range");
      r.layer = detail::expect_size(detail::require_member(o, "layer", path),
                                    detail::join_path(path, "layer"));
      std::string op_s = detail::expect_string(
          detail::require_member(o, "op", path), detail::join_path(path, "op"));
      if (!op_from_name(op_s, &r.op))
        detail::fail(detail::join_path(path, "op"), "unknown op '" + op_s + "'");
      r.role = detail::expect_string(detail::require_member(o, "role", path),
                                     detail::join_path(path, "role"));
      r.output = detail::expect_string(detail::require_member(o, "output", path),
                                       detail::join_path(path, "output"));
      r.weight_binding =
          detail::expect_string(detail::require_member(o, "weight_binding", path),
                                detail::join_path(path, "weight_binding"));
      r.weight_storage =
          detail::expect_uint(detail::require_member(o, "weight_storage", path),
                              detail::join_path(path, "weight_storage"));
      r.dtype = static_cast<int>(detail::expect_int(
          detail::require_member(o, "dtype", path), detail::join_path(path, "dtype")));
      r.layout = static_cast<int>(detail::expect_int(
          detail::require_member(o, "layout", path), detail::join_path(path, "layout")));
      r.shape = detail::expect_int_array(detail::require_member(o, "shape", path),
                                         detail::join_path(path, "shape"));
      const auto& warr =
          detail::expect_array(detail::require_member(o, "writes", path),
                               detail::join_path(path, "writes"));
      for (size_t k = 0; k < warr.arr.size(); ++k)
        r.writes.push_back(detail::expect_uint(
            warr.arr[k], detail::join_path(path, "writes") + "[" + std::to_string(k) + "]"));
      const auto& darr =
          detail::expect_array(detail::require_member(o, "deps", path),
                               detail::join_path(path, "deps"));
      std::set<size_t> seen_dep;
      for (size_t k = 0; k < darr.arr.size(); ++k) {
        std::string dpath = detail::join_path(path, "deps") + "[" + std::to_string(k) + "]";
        int64_t di = detail::expect_int(darr.arr[k], dpath);
        if (di < 0 || static_cast<size_t>(di) >= arr.arr.size())
          detail::fail(dpath, "out of range");
        size_t idx = static_cast<size_t>(di);
        if (!seen_dep.insert(idx).second)
          detail::fail(dpath, "duplicate dependency");
        r.dep_indices.push_back(idx);
      }
      r.padding_equivalent =
          detail::expect_bool(detail::require_member(o, "padding_equivalent", path),
                              detail::join_path(path, "padding_equivalent"));
      r.inputs = detail::expect_string_array(detail::require_member(o, "inputs", path),
                                             detail::join_path(path, "inputs"));
      if (r.inputs.size() < r.dep_indices.size())
        detail::fail(detail::join_path(path, "inputs"),
                     "inputs must have at least as many operands as deps");
      const auto& attrs = detail::expect_object(detail::require_member(o, "attrs", path),
                                                detail::join_path(path, "attrs"));
      for (const auto& kv : attrs.obj)
        r.attrs[kv.first] = detail::expect_string(
            kv.second, detail::join_path(detail::join_path(path, "attrs"), kv.first));
      raw.push_back(std::move(r));
    }
  }

  // Iterative cycle detection over primitive indices (explicit stack, no recursion).
  {
    struct Frame {
      size_t node;
      size_t next_dep;
    };
    std::vector<int> state(raw.size(), 0);
    std::vector<Frame> stack;
    for (size_t start = 0; start < raw.size(); ++start) {
      if (state[start] != 0) continue;
      state[start] = 1;
      stack.clear();
      stack.push_back({start, 0});
      while (!stack.empty()) {
        Frame& f = stack.back();
        if (f.next_dep >= raw[f.node].dep_indices.size()) {
          state[f.node] = 2;
          stack.pop_back();
          continue;
        }
        size_t node = f.node;
        size_t j = f.next_dep++;
        size_t d = raw[node].dep_indices[j];
        if (state[d] == 1) {
          detail::fail(detail::index_path("primitives", node) + ".deps[" +
                           std::to_string(j) + "]",
                       "dependency cycle");
        }
        if (state[d] == 0) {
          state[d] = 1;
          stack.push_back({d, 0});
        }
      }
    }
  }

  ScenarioPlan plan;
  plan.instances = instances;
  plan.primitives.reserve(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    const auto& src = raw[i];
    PrimitiveRelation r;
    r.id = src.id;
    r.module_instance_id = plan.instances[src.instance].id;
    r.template_type = plan.instances[src.instance].template_type;
    r.layer = src.layer;
    r.op = src.op;
    r.role = src.role;
    r.output = src.output;
    r.weight_binding = src.weight_binding;
    r.weight_storage = src.weight_storage;
    r.dtype = src.dtype;
    r.layout = src.layout;
    r.shape = src.shape;
    r.writes = src.writes;
    r.reducer = "";
    r.padding_equivalent = src.padding_equivalent;
    r.input_roles = src.inputs;
    r.attrs = src.attrs;
    const char* op_text = op_to_name(r.op);
    r.contract = {"primitive operation/view/read-write/reducer contract",
                  std::string("op=") + (op_text ? op_text : "Unknown") + ",role=" + r.role,
                  "eligible for legality group/rewrite", true};
    plan.primitives.push_back(std::move(r));
  }
  for (size_t i = 0; i < raw.size(); ++i) {
    for (size_t d : raw[i].dep_indices)
      plan.primitives[i].deps.push_back(plan.primitives[d].id);
  }
  // Operand naming consistency: dependency operands must name the producer's
  // output; extra operands must resolve to declared template inputs.
  for (size_t i = 0; i < plan.primitives.size(); ++i) {
    const auto& p = plan.primitives[i];
    for (size_t j = 0; j < raw[i].dep_indices.size(); ++j) {
      size_t target_idx = raw[i].dep_indices[j];
      const std::string& in_name = p.input_roles[j];
      const std::string& out_name = plan.primitives[target_idx].output;
      if (in_name != out_name)
        detail::fail(detail::index_path("primitives", i) + ".inputs[" +
                         std::to_string(j) + "]",
                     "input '" + in_name + "' does not match dependency output '" +
                         out_name + "'");
    }
    for (size_t j = raw[i].dep_indices.size(); j < p.input_roles.size(); ++j) {
      if (!template_input_set.count(p.input_roles[j]))
        detail::fail(detail::index_path("primitives", i) + ".inputs[" +
                         std::to_string(j) + "]",
                     "unknown template input '" + p.input_roles[j] + "'");
    }
  }
  for (size_t i = 0; i < plan.primitives.size(); ++i) {
    auto v = validate_primitive_relation(plan.primitives[i]);
    if (!v.ok) detail::fail(detail::index_path("primitives", i), v.reason);
  }

  {
    const auto& arr =
        detail::expect_array(detail::require_member(root, "groups", ""), "groups");
    plan.groups.reserve(arr.arr.size());
    std::set<uint64_t> seen_group_ids;
    std::set<uint64_t> covered;
    for (size_t g = 0; g < arr.arr.size(); ++g) {
      std::string path = detail::index_path("groups", g);
      const auto& o = detail::expect_object(arr.arr[g], path);
      RelationGroup grp;
      grp.id = detail::expect_uint(detail::require_member(o, "id", path),
                                   detail::join_path(path, "id"));
      if (!seen_group_ids.insert(grp.id).second)
        detail::fail(detail::join_path(path, "id"),
                     "duplicate group id " + std::to_string(grp.id));
      const auto& parr =
          detail::expect_array(detail::require_member(o, "primitives", path),
                               detail::join_path(path, "primitives"));
      if (parr.arr.empty()) detail::fail(path, "empty group");
      std::set<size_t> in_group;
      std::vector<size_t> indices;
      for (size_t k = 0; k < parr.arr.size(); ++k) {
        std::string ppath = detail::join_path(path, "primitives") + "[" +
                            std::to_string(k) + "]";
        int64_t idx_i = detail::expect_int(parr.arr[k], ppath);
        if (idx_i < 0 || static_cast<size_t>(idx_i) >= plan.primitives.size())
          detail::fail(ppath, "out of range");
        size_t idx = static_cast<size_t>(idx_i);
        if (!in_group.insert(idx).second)
          detail::fail(ppath, "duplicate primitive reference");
        uint64_t pid = plan.primitives[idx].id;
        if (!covered.insert(pid).second)
          detail::fail(ppath, "duplicate primitive coverage");
        indices.push_back(idx);
        grp.primitive_ids.push_back(pid);
      }
      for (size_t a = 0; a < indices.size(); ++a) {
        for (size_t b = a + 1; b < indices.size(); ++b) {
          auto legal = can_group_primitives(plan.primitives[indices[a]],
                                            plan.primitives[indices[b]]);
          if (!legal.ok)
            detail::fail(detail::join_path(path, "primitives") + "[" +
                             std::to_string(b) + "]",
                         legal.reason);
        }
      }
      grp.group_key = detail::expect_string(detail::require_member(o, "group_key", path),
                                            detail::join_path(path, "group_key"));
      grp.contract = detail::parse_contract(
          detail::require_member(o, "contract", path),
          detail::join_path(path, "contract"));
      plan.groups.push_back(std::move(grp));
    }
    if (covered.size() != plan.primitives.size())
      detail::fail("groups", "primitive coverage mismatch");
  }

  plan.plan_contract = detail::parse_contract(
      detail::require_member(root, "plan_contract", ""), "plan_contract");

  {
    const auto& ver = detail::expect_object(
        detail::require_member(root, "verify", ""), "verify");
    bool file_verify_ok = detail::expect_bool(
        detail::require_member(ver, "ok", "verify"), "verify.ok");
    std::string file_verify_reason = detail::expect_string(
        detail::require_member(ver, "reason", "verify"), "verify.reason");
    int64_t ppv = detail::expect_int(
        detail::require_member(root, "progressive_plan_verified", ""),
        "progressive_plan_verified");
    if (ppv != 0 && ppv != 1)
      detail::fail("progressive_plan_verified", "must be 0 or 1");
    ContractResult actual = verify_scenario_plan(plan);
    if (!actual.ok)
      detail::fail("verify.ok", "scenario plan invalid: " + actual.reason);
    if (!file_verify_ok)
      detail::fail("verify.ok",
                   "file verify.ok=false but recomputed verify ok (reason=" +
                       actual.reason + ")");
    if (file_verify_reason != actual.reason)
      detail::fail("verify.reason", "file='" + file_verify_reason +
                                         "' recomputed='" + actual.reason + "'");
    if (ppv != 1)
      detail::fail("progressive_plan_verified",
                   "expected 1 for verified plan, got " + std::to_string(ppv));
  }

  uint64_t legacy_fp = 0;
  std::string content_text;
  {
    const auto& fp = detail::expect_object(
        detail::require_member(root, "fingerprints", ""), "fingerprints");
    legacy_fp = detail::expect_uint(
        detail::require_member(fp, "legacy_scenario", "fingerprints"),
        "fingerprints.legacy_scenario");
    content_text = detail::expect_string(
        detail::require_member(fp, "content", "fingerprints"), "fingerprints.content");
    uint64_t recomputed_legacy = legacy_scenario_fingerprint(plan);
    if (recomputed_legacy != legacy_fp)
      detail::fail("fingerprints.legacy_scenario",
                   "legacy fingerprint mismatch file=" + std::to_string(legacy_fp) +
                       " recomputed=" + std::to_string(recomputed_legacy));
    JsonValue core = root;
    core.obj.erase("source");
    core.obj.erase("fingerprints");
    core.obj.erase("timing_ms");
    core.obj.erase("progressive_plan_verified");
    detail::check_core_value(core, "");
    std::string core_text = detail::serialize_to_string(core);
    uint64_t recomputed_h = kge::cache::fnv1a64(core_text.data(), core_text.size());
    std::string recomputed = std::to_string(recomputed_h);
    if (recomputed != content_text)
      detail::fail("fingerprints.content",
                   "content fingerprint mismatch file=" + content_text +
                       " recomputed=" + recomputed);
  }

  PlanJsonLoadResult result;
  result.plan = std::move(plan);
  result.meta.module = module;
  result.meta.strategy = strategy;
  result.meta.module_params = std::move(module_params);
  result.meta.residue_lengths = std::move(residue_lengths);
  result.meta.source_tool = std::move(source_tool);
  result.meta.source_tool_version = source_tool_version;
  result.meta.timing_ms = std::move(timing_ms);
  result.legacy_fingerprint = legacy_fp;
  result.content_fingerprint = std::move(content_text);
  result.verified = true;
  return result;
}

}  // namespace kge::progressive::plan_json
