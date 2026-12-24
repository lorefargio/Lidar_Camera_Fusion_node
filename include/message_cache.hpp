#ifndef LIDAR_CAMERA_FUSION_NODE_MESSAGE_CACHE_HPP_
#define LIDAR_CAMERA_FUSION_NODE_MESSAGE_CACHE_HPP_

#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <map>
#include <mutex>

namespace fs_fusion {

/// Thread-safe cache of the most recent messages, looked up by timestamp.
template <typename MessagePtr>
class MessageCache {
public:
    explicit MessageCache(size_t capacity) : capacity_(capacity) {}

    /// Returns true if the time went back by more than one second (e.g. the bag was restarted): the
    /// old messages are dropped, otherwise they would never match again.
    bool add(int64_t stamp_ns, MessagePtr msg) {
        std::lock_guard<std::mutex> lock(mutex_);
        const bool restarted = !messages_.empty() && stamp_ns < messages_.rbegin()->first - 1000000000LL;
        if (restarted) messages_.clear();
        messages_[stamp_ns] = std::move(msg);
        while (messages_.size() > capacity_) messages_.erase(messages_.begin());
        return restarted;
    }

    /// Message closest to stamp_ns, or null if none is within the window.
    MessagePtr closest(int64_t stamp_ns, int64_t window_ns) const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto best = messages_.lower_bound(stamp_ns);
        if (best == messages_.end() || (best != messages_.begin() && stamp_ns - std::prev(best)->first < best->first - stamp_ns)) {
            if (best == messages_.begin()) return nullptr;
            --best;
        }
        return std::llabs(best->first - stamp_ns) <= window_ns ? best->second : nullptr;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        messages_.clear();
    }

private:
    size_t capacity_;
    mutable std::mutex mutex_;
    std::map<int64_t, MessagePtr> messages_;
};

} // namespace fs_fusion

#endif // LIDAR_CAMERA_FUSION_NODE_MESSAGE_CACHE_HPP_
