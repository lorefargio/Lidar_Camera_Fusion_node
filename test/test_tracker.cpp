#include <gtest/gtest.h>

#include "cone_tracker.hpp"

#include <map>
#include <random>
#include <set>

using namespace fs_fusion;

namespace {

/// A straight track with a cone every 3 m on each side: blue on the left, yellow on the right. x forward.
class Tracker : public ::testing::Test {
protected:
    Tracker() : tracker(PipelineConfig{}) {}

    static Eigen::Isometry3d pose(double x, double yaw = 0.0) {
        Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
        T.translation().x() = x;
        T.linear() = Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        return T;
    }

    static ConeDetection detection(const Eigen::Isometry3d& T, double x, double y, uint8_t class_id, ConeSource source = ConeSource::kFused) {
        ConeDetection c;
        c.position = (T.inverse() * Eigen::Vector3d(x, y, -0.4)).cast<float>();
        c.class_id = class_id;
        c.source = source;
        c.confidence = class_id == kUnknown ? 0.0f : 0.95f;
        c.in_fov = true;
        if (source == ConeSource::kCameraSize) {
            c.sigma_range = 0.08f * c.position.norm();
            c.sigma_lateral = 0.05f;
        }
        return c;
    }

    std::vector<TrackedCone> step(const std::vector<ConeDetection>& cones, const Eigen::Isometry3d& T = pose(0)) {
        stamp += 100000000;
        return tracker.update(cones, T, stamp, [](const Eigen::Vector3d& p) { return p.x() > 0 && p.norm() < 12; });
    }

    ConeTracker tracker;
    int64_t stamp = 1000000000;
};

} // namespace

TEST_F(Tracker, IdentifiersAreStableWhileTheCarMoves) {
    std::mt19937 rng(1);
    std::normal_distribution<double> noise(0, 0.03), relative(0, 0.05);
    std::map<int, std::set<uint32_t>> ids;  // cone -> identifiers
    for (int scan = 0; scan < 60; ++scan) {
        const auto T = pose(scan * 1.0, 0.03 * std::sin(scan * 0.2));  // 10 m/s
        std::vector<ConeDetection> cones;
        for (int i = 0; i < 30; ++i) {
            for (int side : {-1, 1}) {
                const double x = 3.0 * i, y = side * 1.5, ahead = x - scan * 1.0;
                if (ahead < 2 || ahead > 26) continue;
                const uint8_t class_id = side > 0 ? kBlue : kYellow;
                auto c = detection(T, x + noise(rng), y + noise(rng), class_id, ahead > 18 ? ConeSource::kCameraSize : ConeSource::kFused);
                if (ahead > 18) c.position *= static_cast<float>(1.0 + relative(rng));  // error of the size
                cones.push_back(c);
            }
        }
        for (const auto& t : step(cones, T)) {
            const int i = static_cast<int>(std::lround(t.position.x() / 3.0));
            if (t.position.x() - scan * 1.0 > 15 || t.position.x() < scan * 1.0) continue;
            EXPECT_NEAR(t.position.x(), 3.0 * i, 0.15);
            EXPECT_NEAR(std::abs(t.position.y()), 1.5, 0.15);
            EXPECT_EQ(t.class_id, t.position.y() > 0 ? kBlue : kYellow);
            ids[2 * i + (t.position.y() > 0)].insert(t.id);
        }
    }
    EXPECT_GT(ids.size(), 35u);
    for (const auto& [cone, set] : ids) EXPECT_EQ(set.size(), 1u) << "cone " << cone;
}

TEST_F(Tracker, ShortGapsAreBridged) {
    const auto cone = detection(pose(0), 8, 1, kBlue);
    EXPECT_TRUE(step({cone}).empty());
    EXPECT_TRUE(step({cone}).empty());
    const auto first = step({cone});
    ASSERT_EQ(first.size(), 1u);
    EXPECT_EQ(step({}).size(), 1u);
    EXPECT_EQ(step({}).at(0).missed, 2);
    const auto again = step({cone});
    ASSERT_EQ(again.size(), 1u);
    EXPECT_EQ(again[0].id, first[0].id);
    // Not for long
    for (int i = 0; i < 3; ++i) EXPECT_EQ(step({}).size(), 1u);
    EXPECT_TRUE(step({}).empty());
    EXPECT_EQ(step({cone}).at(0).id, first[0].id);  // but it is remembered
    for (int i = 0; i < 20; ++i) step({});
    EXPECT_EQ(tracker.size(), 0u);  // it should have been seen
}

TEST_F(Tracker, OverlappingTracksAreMerged) {
    std::vector<TrackedCone> tracks;
    for (int i = 0; i < 4; ++i) tracks = step({detection(pose(0), 8, 1, kBlue)});
    const uint32_t id = tracks.at(0).id;
    // For a few scans the cone is split into two clusters, then only the second one remains
    for (int i = 0; i < 4; ++i) step({detection(pose(0), 8, 1, kBlue), detection(pose(0), 8.2, 1, kUnknown, ConeSource::kLidarOnly)});
    tracks = step({detection(pose(0), 8.2, 1, kUnknown, ConeSource::kLidarOnly)});
    ASSERT_EQ(tracks.size(), 1u);
    EXPECT_EQ(tracks[0].id, id);
    EXPECT_EQ(tracks[0].class_id, kBlue);
}

TEST_F(Tracker, LidarOnlyConeKeepsItsClass) {
    for (int i = 0; i < 4; ++i) step({detection(pose(0), 8, 1, kYellow)});
    const auto tracks = step({detection(pose(0), 8.02, 1, kUnknown, ConeSource::kLidarOnly)});
    ASSERT_EQ(tracks.size(), 1u);
    EXPECT_EQ(tracks[0].class_id, kYellow);
    EXPECT_GT(tracks[0].confidence, 0.9f);
}

TEST_F(Tracker, ObjectsTheCameraDoesNotConfirmLoseConfidence) {
    std::vector<TrackedCone> tracks;
    for (int i = 0; i < 15; ++i) tracks = step({detection(pose(0), 8, 1, kUnknown, ConeSource::kLidarOnly)});
    ASSERT_EQ(tracks.size(), 1u);
    EXPECT_EQ(tracks[0].class_id, kUnknown);
    EXPECT_LT(tracks[0].confidence, 0.15f);
}

TEST_F(Tracker, CameraDistanceDoesNotMoveALidarCone) {
    for (int i = 0; i < 4; ++i) step({detection(pose(0), 20, 1, kYellow)});
    const auto tracks = step({detection(pose(0), 21.5, 1.07, kYellow, ConeSource::kCameraSize)});
    ASSERT_EQ(tracks.size(), 1u);
    EXPECT_EQ(tracks[0].missed, 0);
    EXPECT_NEAR(tracks[0].position.x(), 20, 0.05);
}

TEST_F(Tracker, RepeatedCameraDistancesStayUncertain) {
    // The error of the size is the same in every scan: averaging does not remove it
    std::vector<TrackedCone> tracks;
    for (int i = 0; i < 50; ++i) tracks = step({detection(pose(0), 24, 0, kYellow, ConeSource::kCameraSize)});
    ASSERT_EQ(tracks.size(), 1u);
    EXPECT_GT(std::sqrt(tracks[0].covariance(0, 0)), 1.0);
    EXPECT_LT(std::sqrt(tracks[0].covariance(1, 1)), 0.15);
    // The first LiDAR measurement corrects it
    tracks = step({detection(pose(0), 22.5, 0, kYellow)});
    ASSERT_EQ(tracks.size(), 1u);
    EXPECT_NEAR(tracks[0].position.x(), 22.5, 0.05);
}

TEST_F(Tracker, SmallOdometryJumpKeepsTheIdentifiers) {
    // Measured on the April bag: the odometry moves by up to 0.6 m between two scans, and all the cones with it
    const auto scene = [this](const Eigen::Isometry3d& T, const Eigen::Isometry3d& jump) {
        std::vector<ConeDetection> cones;
        for (int i = 1; i < 6; ++i) {
            for (int side : {-1, 1}) cones.push_back(detection(T, 3.0 * i, 1.5 * side, side > 0 ? kBlue : kYellow));
        }
        return step(cones, jump * T);  // same cones around the car, another pose
    };
    std::vector<TrackedCone> before, after;
    for (int i = 0; i < 4; ++i) before = scene(pose(0), pose(0));
    Eigen::Isometry3d jump = pose(0.6, 0.02);
    jump.translation().y() = -0.3;
    after = scene(pose(0), jump);
    ASSERT_EQ(before.size(), 10u);
    ASSERT_EQ(after.size(), 10u);
    EXPECT_EQ(tracker.alignments(), 1u);
    for (size_t i = 0; i < before.size(); ++i) {
        EXPECT_EQ(after[i].id, before[i].id);
        EXPECT_EQ(after[i].missed, 0);
        EXPECT_LT((after[i].position - jump * before[i].position).norm(), 0.02);
    }
}

TEST_F(Tracker, LateScansAreNotAccepted) {
    step({detection(pose(0), 8, 1, kBlue)});
    EXPECT_FALSE(tracker.accepts(stamp - 100000000));
    EXPECT_TRUE(tracker.accepts(stamp + 100000000));
    tracker.reset();  // the bag starts again
    EXPECT_TRUE(tracker.accepts(1));
}

TEST_F(Tracker, OdometryJumpStartsAgain) {
    std::vector<TrackedCone> tracks;
    for (int i = 0; i < 4; ++i) tracks = step({detection(pose(0), 8, 1, kBlue)});
    const uint32_t old_id = tracks.at(0).id;
    EXPECT_TRUE(step({detection(pose(10), 18, 1, kBlue)}, pose(10)).empty());
    EXPECT_EQ(tracker.resets(), 1u);
    step({detection(pose(10), 18, 1, kBlue)}, pose(10));
    tracks = step({detection(pose(10), 18, 1, kBlue)}, pose(10));
    ASSERT_EQ(tracks.size(), 1u);
    EXPECT_NE(tracks[0].id, old_id);
}
