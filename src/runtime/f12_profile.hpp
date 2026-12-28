#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace generativeqc::f12 {

class F12Profiler {
 public:
  struct Entry {
    double inclusive_sec{0.0};
    double exclusive_sec{0.0};
    std::size_t calls{0};
  };

  using SyncFn = void (*)();

  static bool enabled() noexcept {
    static const bool flag = []() {
      const char* env = std::getenv("GQC_F12_PROFILE");
      const char* file_env = std::getenv("GQC_F12_PROFILE_FILE");
      return (env != nullptr && env[0] != '\0' && env[0] != '0') ||
             (file_env != nullptr && file_env[0] != '\0');
    }();
    return flag;
  }

  static const char* output_file_path() noexcept {
    const char* file_env = std::getenv("GQC_F12_PROFILE_FILE");
    return (file_env != nullptr && file_env[0] != '\0') ? file_env : nullptr;
  }

  static F12Profiler& instance() {
    static F12Profiler inst;
    return inst;
  }

  void set_sync_fn(SyncFn fn) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(mu_);
    sync_fn_ = fn;
  }

  void sync_if_needed() const {
    SyncFn fn = nullptr;
    {
      std::lock_guard<std::mutex> lk(mu_);
      fn = sync_fn_;
    }
    if (fn != nullptr) fn();
  }

  void begin_request() {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(mu_);
    totals_.clear();
    by_slot_.clear();
    current_slot_ = "global";
    top_level_accounted_sec_ = 0.0;
    request_active_ = true;
  }

  void set_slot(const char* slot_name) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lk(mu_);
    current_slot_ = (slot_name != nullptr && slot_name[0] != '\0') ? slot_name : "global";
  }

  std::string current_slot() const {
    if (!enabled()) return {};
    std::lock_guard<std::mutex> lk(mu_);
    return current_slot_;
  }

  std::unordered_map<std::string, Entry> snapshot_totals() const {
    std::lock_guard<std::mutex> lk(mu_);
    return totals_;
  }

  void record_hierarchical(const char* stage, double inclusive_sec, double exclusive_sec,
                           bool is_top_level) {
    if (!enabled() || stage == nullptr) return;
    std::lock_guard<std::mutex> lk(mu_);
    auto& e_tot = totals_[stage];
    e_tot.inclusive_sec += inclusive_sec;
    e_tot.exclusive_sec += exclusive_sec;
    e_tot.calls += 1;
    const std::string key = current_slot_ + "::" + stage;
    auto& e_slot = by_slot_[key];
    e_slot.inclusive_sec += inclusive_sec;
    e_slot.exclusive_sec += exclusive_sec;
    e_slot.calls += 1;
    if (is_top_level) {
      top_level_accounted_sec_ += inclusive_sec;
    }
  }

  void finish_request(const char* header, double wall_total_sec) {
    if (!enabled()) return;
    sync_if_needed();
    std::lock_guard<std::mutex> lk(mu_);
    const double sum_exclusive = [&]() {
      double s = 0.0;
      for (const auto& [k, e] : totals_) s += e.exclusive_sec;
      return s;
    }();
    const double unexplained_sec = std::max(0.0, wall_total_sec - sum_exclusive);

    std::vector<std::pair<std::string, Entry>> tot_vec(totals_.begin(), totals_.end());
    std::sort(tot_vec.begin(), tot_vec.end(), [](const auto& a, const auto& b) {
      return a.second.exclusive_sec > b.second.exclusive_sec;
    });
    std::vector<std::pair<std::string, Entry>> slot_vec(by_slot_.begin(), by_slot_.end());
    std::sort(slot_vec.begin(), slot_vec.end(), [](const auto& a, const auto& b) {
      return a.second.exclusive_sec > b.second.exclusive_sec;
    });

    if (const char* path = output_file_path(); path != nullptr) {
      const std::string tmp_path = std::string(path) + ".tmp";
      std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
      if (ofs.good()) {
        auto escape = [](const std::string& s) {
          std::string out;
          out.reserve(s.size() + 8);
          for (char c : s) {
            if (c == '"' || c == '\\') out.push_back('\\');
            out.push_back(c);
          }
          return out;
        };
        ofs << "{\n";
        ofs << "  \"header\": \"" << escape(header ? header : "focal") << "\",\n";
        ofs << "  \"wall_total_sec\": " << wall_total_sec << ",\n";
        ofs << "  \"accounted_exclusive_sec\": " << sum_exclusive << ",\n";
        ofs << "  \"top_level_accounted_sec\": " << top_level_accounted_sec_ << ",\n";
        ofs << "  \"unexplained_sec\": " << unexplained_sec << ",\n";
        ofs << "  \"stages\": [\n";
        for (std::size_t i = 0; i < tot_vec.size(); ++i) {
          const auto& [name, e] = tot_vec[i];
          ofs << "    {\"stage\": \"" << escape(name)
              << "\", \"exclusive_sec\": " << e.exclusive_sec
              << ", \"inclusive_sec\": " << e.inclusive_sec << ", \"calls\": " << e.calls << "}"
              << (i + 1 < tot_vec.size() ? "," : "") << "\n";
        }
        ofs << "  ],\n";
        ofs << "  \"slot_stages\": [\n";
        for (std::size_t i = 0; i < slot_vec.size(); ++i) {
          const auto& [name, e] = slot_vec[i];
          ofs << "    {\"slot_stage\": \"" << escape(name)
              << "\", \"exclusive_sec\": " << e.exclusive_sec
              << ", \"inclusive_sec\": " << e.inclusive_sec << ", \"calls\": " << e.calls << "}"
              << (i + 1 < slot_vec.size() ? "," : "") << "\n";
        }
        ofs << "  ]\n";
        ofs << "}\n";
        ofs.close();
        std::rename(tmp_path.c_str(), path);
      }
    }

    const char* env = std::getenv("GQC_F12_PROFILE");
    if (env != nullptr && env[0] != '\0' && env[0] != '0') {
      std::fprintf(
          stderr,
          "\n=== [GQC_F12_PROFILE] %s (wall=%.3fs, accounted=%.3fs, unexplained=%.3fs) ===\n",
          header != nullptr ? header : "focal", wall_total_sec, sum_exclusive, unexplained_sec);
      std::fprintf(stderr, "  --- Aggregated by stage (sorted by exclusive_sec) ---\n");
      for (const auto& [name, e] : tot_vec) {
        const double pct = wall_total_sec > 0.0 ? (100.0 * e.exclusive_sec / wall_total_sec) : 0.0;
        std::fprintf(stderr, "    %-28s excl=%8.3fs (%5.1f%%)  incl=%8.3fs  calls=%zu\n",
                     name.c_str(), e.exclusive_sec, pct, e.inclusive_sec, e.calls);
      }
      std::fprintf(stderr, "    %-28s excl=%8.3fs (%5.1f%%)\n", "[unexplained]", unexplained_sec,
                   wall_total_sec > 0.0 ? (100.0 * unexplained_sec / wall_total_sec) : 0.0);
      std::fprintf(stderr, "  --- Top slot::stage breakdown (exclusive_sec) ---\n");
      const std::size_t max_rows = std::min<std::size_t>(slot_vec.size(), 40);
      for (std::size_t i = 0; i < max_rows; ++i) {
        const auto& [name, e] = slot_vec[i];
        const double pct = wall_total_sec > 0.0 ? (100.0 * e.exclusive_sec / wall_total_sec) : 0.0;
        std::fprintf(stderr, "    %-40s excl=%8.3fs (%5.1f%%)  incl=%8.3fs  calls=%zu\n",
                     name.c_str(), e.exclusive_sec, pct, e.inclusive_sec, e.calls);
      }
      std::fprintf(stderr, "=== [/GQC_F12_PROFILE] ===\n");
      std::fflush(stderr);
    }

    totals_.clear();
    by_slot_.clear();
    current_slot_ = "global";
    top_level_accounted_sec_ = 0.0;
    request_active_ = false;
  }

  struct Frame {
    double child_sec{0.0};
  };

  static std::vector<Frame>& thread_stack() {
    thread_local std::vector<Frame> st;
    return st;
  }

 private:
  mutable std::mutex mu_;
  SyncFn sync_fn_{nullptr};
  std::string current_slot_{"global"};
  std::unordered_map<std::string, Entry> totals_;
  std::unordered_map<std::string, Entry> by_slot_;
  double top_level_accounted_sec_{0.0};
  bool request_active_{false};
};

class F12ProfileScope {
 public:
  explicit F12ProfileScope(const char* stage, bool gpu_sync = false) noexcept
      : stage_(stage), gpu_sync_(gpu_sync) {
    if (!F12Profiler::enabled()) return;
    try {
      if (gpu_sync_) F12Profiler::instance().sync_if_needed();
      auto& st = F12Profiler::thread_stack();
      depth_ = st.size();
      st.push_back(F12Profiler::Frame{0.0});
      t0_ = std::chrono::steady_clock::now();
      active_ = true;
    } catch (...) {
      // Profiling is best-effort; never call std::terminate() on allocation or sync failure.
      active_ = false;
    }
  }
  ~F12ProfileScope() noexcept {
    if (!active_) return;
    try {
      if (gpu_sync_) F12Profiler::instance().sync_if_needed();
      const auto t1 = std::chrono::steady_clock::now();
      const double incl = std::chrono::duration<double>(t1 - t0_).count();
      auto& st = F12Profiler::thread_stack();
      double child = 0.0;
      if (!st.empty()) {
        child = st.back().child_sec;
        st.pop_back();
      }
      const double excl = std::max(0.0, incl - child);
      if (!st.empty()) {
        st.back().child_sec += incl;
      }
      F12Profiler::instance().record_hierarchical(stage_, incl, excl, depth_ == 0);
    } catch (...) {
      // Swallow best-effort profiling errors to keep destructor noexcept.
    }
  }
  F12ProfileScope(const F12ProfileScope&) = delete;
  F12ProfileScope& operator=(const F12ProfileScope&) = delete;

 private:
  const char* stage_{nullptr};
  bool gpu_sync_{false};
  bool active_{false};
  std::size_t depth_{0};
  std::chrono::steady_clock::time_point t0_{};
};

class F12ProfileSlotScope {
 public:
  explicit F12ProfileSlotScope(const char* slot_name) noexcept {
    if (!F12Profiler::enabled()) return;
    try {
      prev_ = F12Profiler::instance().current_slot();
      F12Profiler::instance().set_slot(slot_name);
      active_ = true;
    } catch (...) {
      active_ = false;
    }
  }
  ~F12ProfileSlotScope() noexcept {
    if (!active_) return;
    try {
      F12Profiler::instance().set_slot(prev_.c_str());
    } catch (...) {
    }
  }
  F12ProfileSlotScope(const F12ProfileSlotScope&) = delete;
  F12ProfileSlotScope& operator=(const F12ProfileSlotScope&) = delete;

 private:
  bool active_{false};
  std::string prev_;
};

}  // namespace generativeqc::f12
