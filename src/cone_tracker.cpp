#include "cone_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <tuple>

namespace fs_fusion {

namespace {

constexpr double kGate = 11.8;                 // squared Mahalanobis distance: 3 sigma with 2 degrees of freedom
constexpr double kMaxLateral = 0.5;            // (m) limits that hold however uncertain a cone is:
constexpr double kMaxRange = 0.7;              //     the cones of a track can be 3 m apart
constexpr double kMaxRangeVisual = 2.0;
constexpr double kUncertain = 0.3;             // (m) only a distance estimated from the size is worse than this
constexpr double kSameCone = 0.25;             // (m) two cones cannot stand closer than the width of their base
constexpr double kPoseSigma = 0.04;            // (m) odometry and synchronisation, from one scan to the next
constexpr double kHeadingSigma = 0.004;        // (rad)
constexpr double kDrift = 0.03;                // (m/sqrt(s)) of the odometry
constexpr double kMemory = 0.7;                // the errors of successive scans are correlated: never trust the
                                               // mean of many scans more than this fraction of one measurement
constexpr int kGhost = 1000000;
constexpr int kMaxExpectedMisses = 15;         // scans in which a cone should have been seen
constexpr double kMaxSpeed = 40.0;             // (m/s) faster than the car: the odometry jumped
constexpr double kMaxJump = 1.0;                // (m) smaller jumps are found by comparing the cones, 3 m apart
constexpr double kMinJump = 0.10;              // (m)
constexpr double kJumpAgreement = 0.15;        // (m)
constexpr double kMaxTurn = 0.5;               // (rad per scan)

} // namespace

void ConeTracker::reset() {
    tracks_.clear();
    last_stamp_ns_ = 0;
}

ConeTracker::Measurement ConeTracker::toWorld(const ConeDetection& cone, const Eigen::Isometry3d& T_world_lidar) const {
    Measurement m;
    m.position = T_world_lidar * cone.position.cast<double>();
    m.ray = (m.position - T_world_lidar.translation()).head<2>();
    const double distance = m.ray.norm();
    m.ray = distance > 1e-3 ? Eigen::Vector2d(m.ray / distance) : Eigen::Vector2d::UnitX();
    m.sigma_range = std::hypot(cone.sigma_range, kPoseSigma);
    m.sigma_lateral = std::hypot(std::hypot(cone.sigma_lateral, kPoseSigma), kHeadingSigma * distance);
    const Eigen::Vector2d side(-m.ray.y(), m.ray.x());
    m.covariance = m.sigma_range * m.sigma_range * m.ray * m.ray.transpose() +
                   m.sigma_lateral * m.sigma_lateral * side * side.transpose();
    return m;
}

void ConeTracker::align(const std::vector<Measurement>& measurements) {
    // 1. Displacements between every cone and the tracks around it
    std::vector<Eigen::Vector2d> shifts;
    size_t cones = 0;
    for (const auto& m : measurements) {
        if (m.sigma_range > kUncertain) continue;
        const size_t before = shifts.size();
        for (const auto& track : tracks_) {
            if (track.cone.covariance.trace() > kUncertain * kUncertain) continue;
            const Eigen::Vector2d d = m.position.head<2>() - track.cone.position.head<2>();
            if (d.norm() < kMaxJump) shifts.push_back(d);
        }
        cones += shifts.size() > before;
    }

    // 2. The most common one
    Eigen::Vector2d shift = Eigen::Vector2d::Zero();
    size_t votes = 0;
    for (const auto& candidate : shifts) {
        Eigen::Vector2d sum = Eigen::Vector2d::Zero();
        size_t n = 0;
        for (const auto& other : shifts) {
            if ((other - candidate).norm() > kJumpAgreement) continue;
            sum += other;
            ++n;
        }
        if (n > votes) {
            votes = n;
            shift = sum / static_cast<double>(n);
        }
    }
    if (votes < 4 || 2 * votes < cones) return;

    // 3. Rotation and translation from the pairs that agree
    std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> pairs;  // track, cone
    Eigen::Vector2d track_mean = Eigen::Vector2d::Zero(), cone_mean = track_mean;
    for (const auto& m : measurements) {
        if (m.sigma_range > kUncertain) continue;
        for (const auto& track : tracks_) {
            if (track.cone.covariance.trace() > kUncertain * kUncertain) continue;
            const Eigen::Vector2d from = track.cone.position.head<2>(), to = m.position.head<2>();
            if ((to - from - shift).norm() > kJumpAgreement) continue;
            pairs.emplace_back(from, to);
            track_mean += from;
            cone_mean += to;
        }
    }
    track_mean /= static_cast<double>(pairs.size());
    cone_mean /= static_cast<double>(pairs.size());
    double sine = 0.0, cosine = 0.0;
    for (const auto& [from, to] : pairs) {
        const Eigen::Vector2d a = from - track_mean, b = to - cone_mean;
        sine += a.x() * b.y() - a.y() * b.x();
        cosine += a.dot(b);
    }
    const double angle = std::atan2(sine, cosine);
    if ((cone_mean - track_mean).norm() < kMinJump && std::abs(angle) < 0.01) return;
    const Eigen::Rotation2Dd R(angle);
    for (auto& track : tracks_) {
        track.cone.position.head<2>() = R * (track.cone.position.head<2>() - track_mean) + cone_mean;
    }
    ++alignments_;
}

std::optional<double> ConeTracker::gate(const Track& track, const Measurement& m, bool visual) const {
    const Eigen::Vector2d d = m.position.head<2>() - track.cone.position.head<2>();
    const double along = std::abs(d.dot(m.ray));
    const double across = std::abs(d.x() * m.ray.y() - d.y() * m.ray.x());
    // A cone known only by its size can be as wrong as the measurement
    const double track_sigma = std::sqrt(m.ray.dot(track.cone.covariance * m.ray));
    const double max_range = visual || track_sigma > kUncertain ? kMaxRangeVisual : kMaxRange;
    if (across > kMaxLateral || along > max_range) return std::nullopt;
    const double squared = d.dot((track.cone.covariance + m.covariance).inverse() * d);
    return squared <= kGate ? std::optional<double>(squared) : std::nullopt;
}

void ConeTracker::correct(Track& track, const ConeDetection& cone, const Measurement& m, int64_t stamp_ns) const {
    TrackedCone& t = track.cone;
    const Eigen::Matrix2d prior = t.covariance;
    const Eigen::Matrix2d gain = prior * (prior + m.covariance).inverse();
    t.position.head<2>() += gain * (m.position.head<2>() - t.position.head<2>());
    t.position.z() += 0.5 * gain.trace() * (m.position.z() - t.position.z());
    t.covariance = (Eigen::Matrix2d::Identity() - gain) * prior;
    t.covariance = 0.5 * (t.covariance + t.covariance.transpose()).eval();

    const Eigen::Vector2d side(-m.ray.y(), m.ray.x());
    for (const auto& [axis, sigma] : {std::pair(m.ray, m.sigma_range), std::pair(side, m.sigma_lateral)}) {
        const double floor = std::min(axis.dot(prior * axis), std::pow(kMemory * sigma, 2));
        const double variance = axis.dot(t.covariance * axis);
        if (variance < floor) t.covariance += (floor - variance) * axis * axis.transpose();
    }

    ++t.observations;
    t.missed = 0;
    track.last_seen_ns = stamp_ns;
    if (cone.class_id != kUnknown && cone.class_id < track.votes.size()) {
        track.votes[cone.class_id] += cone.confidence * (cone.source == ConeSource::kCameraSize ? 0.5f : 1.0f);
        ++track.class_observations;
        track.unconfirmed = 0;
    } else if (cone.in_fov) {
        ++track.unconfirmed;
    }
}

std::vector<TrackedCone> ConeTracker::update(const std::vector<ConeDetection>& cones, const Eigen::Isometry3d& T_world_lidar,
                                             int64_t stamp_ns, const Visibility& visible) {
    // 1. Time and motion of the car
    if (last_stamp_ns_ != 0) {
        const double dt = static_cast<double>(stamp_ns - last_stamp_ns_) * 1e-9;
        const Eigen::Isometry3d motion = last_pose_.inverse() * T_world_lidar;
        const double limit = kMaxSpeed * std::max(dt, 0.05);
        const double turn = std::abs(Eigen::AngleAxisd(motion.linear()).angle());
        if (motion.translation().norm() > limit || turn > kMaxTurn * std::max(1.0, dt / 0.1)) {
            if (!tracks_.empty()) ++resets_;
            reset();
        }
        for (auto& track : tracks_) track.cone.covariance += kDrift * kDrift * dt * Eigen::Matrix2d::Identity();
    }
    last_stamp_ns_ = stamp_ns;
    last_pose_ = T_world_lidar;

    // 2. Closest pairs first, each cone and each track once
    std::vector<Measurement> measurements;
    for (const auto& cone : cones) measurements.push_back(toWorld(cone, T_world_lidar));
    align(measurements);
    std::vector<std::tuple<double, size_t, size_t>> pairs;
    for (size_t i = 0; i < cones.size(); ++i) {
        for (size_t j = 0; j < tracks_.size(); ++j) {
            const auto distance = gate(tracks_[j], measurements[i], cones[i].source == ConeSource::kCameraSize);
            if (distance) pairs.emplace_back(*distance, i, j);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    std::vector<bool> used(cones.size(), false), seen(tracks_.size(), false);
    for (const auto& [distance, i, j] : pairs) {
        if (used[i] || seen[j]) continue;
        used[i] = seen[j] = true;
        correct(tracks_[j], cones[i], measurements[i], stamp_ns);
    }

    // 3. Tracks without a cone
    const Eigen::Isometry3d T_lidar_world = T_world_lidar.inverse();
    for (size_t j = 0; j < tracks_.size(); ++j) {
        if (seen[j]) continue;
        Track& track = tracks_[j];
        ++track.cone.missed;
        // Two tracks started from wrong distances of the same cone: the one that was not seen is a ghost
        for (size_t i = 0; i < cones.size() && track.cone.missed < kGhost; ++i) {
            const Eigen::Vector2d& ray = measurements[i].ray;
            if (std::sqrt(ray.dot(track.cone.covariance * ray)) > kUncertain && gate(track, measurements[i], false)) track.cone.missed = kGhost;
        }
        for (size_t other = 0; other < seen.size() && track.cone.missed < kGhost; ++other) {
            TrackedCone& kept = tracks_[other].cone;
            if (!seen[other] || (kept.position - track.cone.position).head<2>().norm() > kSameCone) continue;
            // The same cone twice: keep the older identity and all the votes
            kept.id = std::min(kept.id, track.cone.id);
            kept.observations += track.cone.observations;
            for (size_t c = 0; c < track.votes.size(); ++c) tracks_[other].votes[c] += track.votes[c];
            tracks_[other].class_observations += track.class_observations;
            track.cone.missed = kGhost;
        }
    }
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), [&](const Track& track) {
        const int missed = track.cone.missed;
        if (missed == 0) return false;
        if (missed >= kGhost) return true;
        if (track.cone.observations < static_cast<uint32_t>(config_.track_confirmations)) return missed > config_.track_max_missed;
        if (static_cast<double>(stamp_ns - track.last_seen_ns) * 1e-9 > config_.track_memory_s) return true;
        return missed > kMaxExpectedMisses && visible(T_lidar_world * track.cone.position);
    }), tracks_.end());

    // 4. New cones
    for (size_t i = 0; i < cones.size(); ++i) {
        if (used[i]) continue;
        Track track;
        track.cone.id = next_id_++;
        track.cone.position = measurements[i].position;
        track.cone.covariance = measurements[i].covariance;
        correct(track, cones[i], measurements[i], stamp_ns);
        track.cone.covariance = measurements[i].covariance;
        tracks_.push_back(track);
    }

    // 5. Output
    std::vector<TrackedCone> out;
    for (auto& track : tracks_) {
        TrackedCone& cone = track.cone;
        float total = 0.0f;
        for (float v : track.votes) total += v;
        if (total > 0.0f) {
            const auto best = std::max_element(track.votes.begin(), track.votes.end());
            cone.class_id = static_cast<uint8_t>(best - track.votes.begin());
            cone.confidence = *best / total * (1.0f - std::pow(0.5f, static_cast<float>(track.class_observations)));
        } else {
            // Perhaps not a cone, if the camera keeps looking at it without seeing one
            cone.confidence = 0.5f * std::pow(0.9f, static_cast<float>(track.unconfirmed));
        }
        if (cone.observations >= static_cast<uint32_t>(config_.track_confirmations) && cone.missed <= config_.track_max_missed) out.push_back(cone);
    }
    return out;
}

} // namespace fs_fusion
