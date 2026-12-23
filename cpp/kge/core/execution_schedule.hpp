#pragma once

#include "relation_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace kge::moe {

struct GroupSchedule {
  size_t group_index = 0;
  int expert = -1;
  size_t rows = 0;
  size_t buffer_slot = 0;
  size_t wave = 0;
  size_t stream = 0;
};

struct BufferSlot {
  size_t slot = 0;
  int expert = -1;
  size_t max_rows = 0;
  size_t groups = 0;
  size_t byte_offset = 0;
  size_t byte_size = 0;
};

struct ScheduleEvent {
  size_t from_group = 0;
  size_t to_group = 0;
  std::string reason;
};

struct PlanSchedule {
  std::vector<GroupSchedule> groups;
  std::vector<BufferSlot> slots;
  size_t peak_rows = 0;
  size_t peak_bytes = 0;
  size_t double_buffered_groups = 0;
  size_t stream_count = 0;
  std::vector<ScheduleEvent> events;
  size_t workspace_bytes = 0;
  size_t join_events = 0;
  bool verified = false;
  uint64_t fingerprint = 0;
};

inline uint64_t plan_fingerprint(const ExecutionPlan& plan) {
  uint64_t h = 1469598103934665603ULL;
  auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
  mix(plan.tokens); mix(plan.relations); mix(plan.groups.size());
  for (const auto& g : plan.groups) {
    mix(static_cast<uint64_t>(g.expert + 1));
    mix(g.members.size()); mix(g.reads.size()); mix(g.writes.size());
    for (const auto& m : g.members) { mix(m.relation_id); mix(m.start); mix(m.length); }
    for (size_t i = 0; i < g.reads.size() && i < 16; ++i) { mix(g.reads[i]); mix(g.writes[i]); }
  }
  return h;
}

inline PlanSchedule build_schedule(const ExecutionPlan& plan, size_t width,
                                   size_t elem_bytes = 2, bool double_buffer = true,
                                   size_t streams = 1) {
  PlanSchedule out;
  if (!streams) streams = 1;
  auto expert_ix = [&](int e) -> size_t {
    return e >= 0 ? static_cast<size_t>(e) : 0;
  };
  std::vector<std::vector<size_t>> expert_slots;
  for (const auto& g : plan.groups) {
    size_t eix = expert_ix(g.expert);
    if (eix >= expert_slots.size()) expert_slots.resize(eix + 1);
    size_t slot_id = 0;
    if (double_buffer && !expert_slots[eix].empty()) {
      slot_id = expert_slots[eix].size() >= 2 ? out.double_buffered_groups % 2 : 1;
      if (expert_slots[eix].size() < 2) {
        expert_slots[eix].push_back(out.slots.size());
        out.slots.push_back({out.slots.size(), g.expert, 0, 0});
      }
      slot_id = expert_slots[eix][out.double_buffered_groups % 2];
      out.double_buffered_groups++;
    } else {
      slot_id = out.slots.size();
      expert_slots[eix].push_back(slot_id);
      out.slots.push_back({slot_id, g.expert, 0, 0});
      if (double_buffer) out.double_buffered_groups++;
    }
    GroupSchedule gs;
    gs.group_index = out.groups.size();
    gs.expert = g.expert;
    gs.rows = g.reads.size();
    gs.buffer_slot = slot_id;
    gs.wave = out.groups.size();
    gs.stream = out.groups.size() % streams;
    out.groups.push_back(gs);
    out.slots[slot_id].max_rows = std::max(out.slots[slot_id].max_rows, gs.rows);
    out.slots[slot_id].groups++;
    out.peak_rows = std::max(out.peak_rows, gs.rows);
  }
  // Explicit workspace offsets and event dependencies derived from slot/stream plan.
  size_t workspace_off = 0;
  for (auto& sl : out.slots) {
    sl.byte_size = sl.max_rows * width * elem_bytes;
    sl.byte_offset = workspace_off;
    workspace_off += sl.byte_size;
  }
  out.workspace_bytes = workspace_off;
  std::vector<size_t> last_by_slot(out.slots.size(), static_cast<size_t>(-1));
  std::vector<size_t> last_by_stream(streams, static_cast<size_t>(-1));
  for (size_t i = 0; i < out.groups.size(); ++i) {
    const auto& g = out.groups[i];
    if (g.buffer_slot < last_by_slot.size() && last_by_slot[g.buffer_slot] != static_cast<size_t>(-1))
      out.events.push_back({last_by_slot[g.buffer_slot], i, "slot_reuse"});
    if (g.stream < last_by_stream.size() && last_by_stream[g.stream] != static_cast<size_t>(-1))
      out.events.push_back({last_by_stream[g.stream], i, "stream_order"});
    if (g.buffer_slot < last_by_slot.size()) last_by_slot[g.buffer_slot] = i;
    if (g.stream < last_by_stream.size()) last_by_stream[g.stream] = i;
  }
  out.join_events = out.groups.empty() ? 0 : (out.groups.size() > 1 ? 1 : 0);
  out.stream_count = std::min(streams, std::max<size_t>(1, plan.groups.size()));
  size_t total_rows = 0;
  for (const auto& s : out.slots) total_rows += s.max_rows;
  out.peak_bytes = total_rows * width * elem_bytes;
  out.verified = true;
  if (out.workspace_bytes != out.peak_bytes) out.verified = false;
  for (const auto& ev : out.events) {
    if (ev.from_group >= out.groups.size() || ev.to_group >= out.groups.size() ||
        ev.from_group >= ev.to_group) out.verified = false;
  }
  for (const auto& g : out.groups) {
    if (g.buffer_slot >= out.slots.size() || g.stream >= out.stream_count ||
        g.wave >= out.groups.size()) out.verified = false;
  }
  if (!out.verified) throw std::invalid_argument("invalid schedule dependencies/workspace");
  out.stream_count = std::min(streams, std::max<size_t>(1, plan.groups.size()));
  out.fingerprint = plan_fingerprint(plan);
  out.fingerprint ^= static_cast<uint64_t>(width) * 1099511628211ULL;
  out.fingerprint ^= static_cast<uint64_t>(elem_bytes) * 1099511628211ULL;
  out.fingerprint ^= static_cast<uint64_t>(streams) * 1099511628211ULL;
  return out;
}

inline std::string schedule_to_json(const PlanSchedule& s) {
  std::ostringstream os;
  os << "{\"fingerprint\":" << s.fingerprint
     << ",\"peak_rows\":" << s.peak_rows
     << ",\"peak_bytes\":" << s.peak_bytes
     << ",\"double_buffered_groups\":" << s.double_buffered_groups
     << ",\"stream_count\":" << s.stream_count
     << ",\"slots\":[";
  for (size_t i = 0; i < s.slots.size(); ++i) {
    if (i) os << ",";
    const auto& b = s.slots[i];
    os << "{\"slot\":" << b.slot << ",\"expert\":" << b.expert
       << ",\"max_rows\":" << b.max_rows << ",\"groups\":" << b.groups << "}";
  }
  os << "],\"groups\":[";
  for (size_t i = 0; i < s.groups.size(); ++i) {
    if (i) os << ",";
    const auto& g = s.groups[i];
    os << "{\"group\":" << g.group_index << ",\"expert\":" << g.expert
       << ",\"rows\":" << g.rows << ",\"slot\":" << g.buffer_slot
       << ",\"stream\":" << g.stream << ",\"wave\":" << g.wave << "}";
  }
  os << "],\"workspace_slots\":[";
  for (size_t i = 0; i < s.slots.size(); ++i) {
    if (i) os << ",";
    const auto& b = s.slots[i];
    os << "{\"slot\":" << b.slot << ",\"byte_offset\":" << b.byte_offset
       << ",\"byte_size\":" << b.byte_size << "}";
  }
  os << "],\"events\":[";
  for (size_t i = 0; i < s.events.size(); ++i) {
    if (i) os << ",";
    const auto& e = s.events[i];
    os << "{\"from\":" << e.from_group << ",\"to\":" << e.to_group
       << ",\"reason\":\"" << e.reason << "\"}";
  }
  os << "],\"workspace_bytes\":" << s.workspace_bytes
     << ",\"join_events\":" << s.join_events
     << ",\"verified\":" << (s.verified ? "true" : "false") << "}";
  return os.str();
}

inline std::string plan_to_dot(const ExecutionPlan& plan, const PlanSchedule* sched = nullptr) {
  std::ostringstream os;
  os << "digraph ExecutionPlan {\n  rankdir=LR;\n  node [shape=box];\n";
  for (size_t i = 0; i < plan.groups.size(); ++i) {
    const auto& g = plan.groups[i];
    os << "  g" << i << " [label=\"group " << i << "\\nexpert=" << g.expert
       << " rows=" << g.reads.size() << "\\nmembers=" << g.members.size();
    if (sched && i < sched->groups.size()) os << "\\nslot=" << sched->groups[i].buffer_slot
        << " stream=" << sched->groups[i].stream;
    os << "\"];\n";
  }
  for (size_t i = 0; i + 1 < plan.groups.size(); ++i)
    os << "  g" << i << " -> g" << (i + 1) << ";\n";
  os << "}\n";
  return os.str();
}

inline std::string plan_to_json(const ExecutionPlan& plan, const PlanSchedule& sched) {
  std::ostringstream os;
  os << "{\"tokens\":" << plan.tokens << ",\"relations\":" << plan.relations
     << ",\"group_count\":" << plan.groups.size()
     << ",\"rewrite_verified\":" << (plan.rewrite_verified ? 1 : 0)
     << ",\"groups\":[";
  for (size_t i = 0; i < plan.groups.size(); ++i) {
    if (i) os << ",";
    const auto& g = plan.groups[i];
    os << "{\"index\":" << i << ",\"expert\":" << g.expert
       << ",\"rows\":" << g.reads.size() << ",\"members\":" << g.members.size()
       << ",\"reads\":[";
    for (size_t j = 0; j < g.reads.size(); ++j) { if (j) os << ","; os << g.reads[j]; }
    os << "],\"writes\":[";
    for (size_t j = 0; j < g.writes.size(); ++j) { if (j) os << ","; os << g.writes[j]; }
    os << "]}";
  }
  os << "],\"schedule\":" << schedule_to_json(sched) << "}";
  return os.str();
}

}  // namespace kge::moe
