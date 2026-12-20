#pragma once

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace kge::moe {

// One coordinating thread, one synchronous batch at a time. Nothing in a
// worker may outlive run(), including on an exception while queuing tasks.
class ThreadPool {
 public:
  explicit ThreadPool(int n) {
    if (n <= 0) throw std::invalid_argument("planner threads must be positive");
    used_.resize(n);
    try {
      for (int i = 0; i < n; ++i) threads_.emplace_back([this, i] { loop(i); });
      std::unique_lock<std::mutex> lock(mu_);
      done_.wait(lock, [&] { return ready_ == threads_.size(); });
    } catch (...) {
      shutdown();
      throw;
    }
  }
  ~ThreadPool() { shutdown(); }
  size_t size() const { return threads_.size(); }
  void reset_usage() { std::fill(used_.begin(), used_.end(), 0); }
  size_t workers_used() const { return std::count(used_.begin(), used_.end(), 1); }

  template<class F>
  void run(size_t tasks, F fn) {
    std::unique_lock<std::mutex> lock(mu_);
    if (stop_ || pending_) throw std::logic_error("planner pool unavailable");
    try {
      for (size_t i = 0; i < tasks; ++i) {
        queue_.emplace_back([&fn, i] { fn(i); });
        ++pending_;
      }
    } catch (...) {
      queue_.clear();
      pending_ = 0;
      throw;
    }
    work_.notify_all();
    done_.wait(lock, [&] { return !pending_; });
    if (error_) std::rethrow_exception(std::exchange(error_, nullptr));
  }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    work_.notify_all();
    for (auto& t : threads_) if (t.joinable()) t.join();
  }

 private:
  void loop(size_t worker) {
    std::unique_lock<std::mutex> lock(mu_);
    ++ready_;
    done_.notify_one();
    for (;;) {
      work_.wait(lock, [&] { return stop_ || !queue_.empty(); });
      if (queue_.empty()) return;
      auto task = std::move(queue_.front());
      queue_.pop_front();
      used_[worker] = 1;
      lock.unlock();
      std::exception_ptr failure;
      try { task(); } catch (...) { failure = std::current_exception(); }
      lock.lock();
      if (failure && !error_) error_ = failure;
      if (--pending_ == 0) done_.notify_one();
    }
  }

  std::vector<std::thread> threads_;
  std::vector<unsigned char> used_;
  std::deque<std::function<void()>> queue_;
  std::mutex mu_;
  std::condition_variable work_, done_;
  std::exception_ptr error_;
  size_t pending_ = 0, ready_ = 0;
  bool stop_ = false;
};

}  // namespace kge::moe
