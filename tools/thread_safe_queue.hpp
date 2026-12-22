#ifndef TOOLS__THREAD_SAFE_QUEUE_HPP
#define TOOLS__THREAD_SAFE_QUEUE_HPP

#include <condition_variable>
#include <functional>
#include <iostream>
#include <mutex>
#include <queue>
#include <utility>

namespace tools
{
template <typename T, bool PopWhenFull = false>
class ThreadSafeQueue
{
public:
  ThreadSafeQueue(
    size_t max_size, std::function<void(void)> full_handler = [] {})
  : max_size_(max_size), full_handler_(std::move(full_handler))
  {
  }

  void push(const T & value)
  {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      if (closed_) return;

      if (queue_.size() >= max_size_) {
        if (PopWhenFull) {
          queue_.pop();
        } else {
          full_handler_();
          return;
        }
      }

      queue_.push(value);
    }
    not_empty_condition_.notify_one();
  }

  void push(T && value)
  {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      if (closed_) return;

      if (queue_.size() >= max_size_) {
        if (PopWhenFull) {
          queue_.pop();
        } else {
          full_handler_();
          return;
        }
      }

      queue_.push(std::move(value));
    }
    not_empty_condition_.notify_one();
  }

  // 可被 close() 中断的阻塞弹出：队列关闭且为空时返回 false，防止线程退出死锁
  bool pop_wait(T & value)
  {
    std::unique_lock<std::mutex> lock(mutex_);
    not_empty_condition_.wait(lock, [this] { return !queue_.empty() || closed_; });
    if (queue_.empty()) return false;
    value = std::move(queue_.front());
    queue_.pop();
    return true;
  }

  void pop(T & value)
  {
    std::unique_lock<std::mutex> lock(mutex_);

    not_empty_condition_.wait(lock, [this] { return !queue_.empty() || closed_; });

    if (queue_.empty()) {
      return;
    }

    value = std::move(queue_.front());
    queue_.pop();
  }

  // 非阻塞弹出：队列空时立即返回 false，不等待。
  // 供 imu_at() 等"不能阻塞主循环"的场景使用（2026-12-09 加）。
  bool try_pop(T & value)
  {
    std::unique_lock<std::mutex> lock(mutex_);
    if (queue_.empty()) return false;
    value = std::move(queue_.front());
    queue_.pop();
    return true;
  }

  T pop()
  {
    std::unique_lock<std::mutex> lock(mutex_);

    not_empty_condition_.wait(lock, [this] { return !queue_.empty() || closed_; });
    if (queue_.empty()) return T{};

    T value = std::move(queue_.front());
    queue_.pop();
    return value;
  }

  T front()
  {
    std::unique_lock<std::mutex> lock(mutex_);

    not_empty_condition_.wait(lock, [this] { return !queue_.empty() || closed_; });
    if (queue_.empty()) return T{};

    return queue_.front();
  }

  void back(T & value)
  {
    std::unique_lock<std::mutex> lock(mutex_);

    if (queue_.empty()) {
      std::cerr << "Error: Attempt to access the back of an empty queue." << std::endl;
      return;
    }

    value = queue_.back();
  }

  bool empty()
  {
    std::unique_lock<std::mutex> lock(mutex_);
    return queue_.empty();
  }

  // 等待队列非空或被 close()，返回 false 表示队列已关闭且为空
  bool wait_not_empty() const
  {
    std::unique_lock<std::mutex> lock(mutex_);
    not_empty_condition_.wait(lock, [this] { return !queue_.empty() || closed_; });
    return !queue_.empty();
  }

  void clear()
  {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      while (!queue_.empty()) {
        queue_.pop();
      }
    }
    not_empty_condition_.notify_all();
  }

  void close()
  {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      closed_ = true;
    }
    not_empty_condition_.notify_all();
  }

  bool is_closed() const
  {
    std::unique_lock<std::mutex> lock(mutex_);
    return closed_;
  }

private:
  std::queue<T> queue_;
  size_t max_size_;
  mutable std::mutex mutex_;
  mutable std::condition_variable not_empty_condition_;
  std::function<void(void)> full_handler_;
  bool closed_ = false;
};

}  // namespace tools

#endif  // TOOLS__THREAD_SAFE_QUEUE_HPP
