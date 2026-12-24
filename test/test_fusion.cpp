#include <gtest/gtest.h>

#include "fusion_engine.hpp"
#include "fusion_statistics.hpp"
#include "message_cache.hpp"

#include <opencv2/imgproc.hpp>

#include <memory>

using namespace fs_fusion;

namespace {

class Fusion : public ::testing::Test {
protected:
    Fusion() : engine(PipelineConfig{}) {
        camera.P << 1000, 0, 480, 0, 0, 1000, 270, 0, 0, 0, 1, 0;
        camera.width = 960;
        camera.height = 540;
        T.linear() << 1, 0, 0, 0, 0, -1, 0, 1, 0;  // nominal mounting
        T.translation() = Eigen::Vector3d(0.05, -0.05, -0.04);
        semantic = cv::Mat::zeros(540, 960, CV_8U);
        instance = cv::Mat::zeros(540, 960, CV_8U);
    }

    /// Points on the front of a cone standing on the ground, 0.52 m below the LiDAR.
    std::vector<Eigen::Vector3f> cone(float x, float y, float height = 0.3f) const {
        std::vector<Eigen::Vector3f> points;
        for (float z = 0.03f; z < height; z += 0.03f) {
            for (float dx = -0.06f; dx <= 0.061f; dx += 0.03f) points.emplace_back(x + dx * (1 - z / 0.6f), y, -0.52f + z);
        }
        return points;
    }

    void addCluster(const std::vector<Eigen::Vector3f>& points) {
        clusters.emplace_back();
        for (const auto& p : points) {
            pcl::PointXYZI q;
            q.getVector3fMap() = p;
            clusters.back().push_back(static_cast<int>(cone_points.size()));
            cone_points.push_back(q);
        }
        addObstacle(points);
    }

    void addObstacle(const std::vector<Eigen::Vector3f>& points) {
        for (const auto& p : points) {
            pcl::PointXYZI q;
            q.getVector3fMap() = p;
            obstacles.push_back(q);
        }
    }

    /// Draws the mask of a cone at a given position.
    void draw(uint8_t class_id, float x, float y, float height = 0.325f, float width = 0.2f) {
        const auto pixel = [&](float px, float pz) {
            const Eigen::Vector3d h = camera.P * (T * Eigen::Vector3d(px, y, pz)).homogeneous();
            return cv::Point(static_cast<int>(h.x() / h.z()), static_cast<int>(h.y() / h.z()));
        };
        const cv::Rect box(pixel(x - width / 2, -0.52f + height), pixel(x + width / 2, -0.52f));
        semantic(box & cv::Rect(0, 0, 960, 540)) = class_id;
        instance(box & cv::Rect(0, 0, 960, 540)) = ++instances;
    }

    FusionResult fuse(bool use_instances = true) const {
        return engine.fuse(cone_points, clusters, obstacles, engine.segment(semantic, use_instances ? instance : cv::Mat()), T, camera);
    }

    FusionEngine engine;
    CameraModel camera;
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    cv::Mat semantic, instance;
    uint8_t instances = 0;
    FusionEngine::Cloud cone_points, obstacles;
    std::vector<std::vector<int>> clusters;
};

} // namespace

TEST_F(Fusion, ProjectionRoundTrip) {
    const Eigen::Vector3d p(1.2, -0.3, 8.0);
    Eigen::Vector2d uv;
    ASSERT_TRUE(camera.project(p, uv));
    EXPECT_LT((camera.backProject(uv, p.z()) - p).norm(), 1e-9);
    EXPECT_FALSE(camera.project(Eigen::Vector3d(0, 0, -5), uv));
    EXPECT_FALSE(camera.project(Eigen::Vector3d(10, 0, 5), uv));
}

TEST_F(Fusion, ClusterTakesTheClassOfItsMask) {
    addCluster(cone(-1, 6));
    addCluster(cone(1, 6));
    draw(kBlue, -1, 6);
    draw(kYellow, 1, 6);
    const auto result = fuse();
    ASSERT_EQ(result.cones.size(), 2u);
    EXPECT_EQ(result.cones[0].class_id, kBlue);
    EXPECT_EQ(result.cones[1].class_id, kYellow);
    EXPECT_EQ(result.cones[0].source, ConeSource::kFused);
    EXPECT_GT(result.cones[0].confidence, 0.9f);
}

TEST_F(Fusion, TouchingConesOfDifferentColours) {
    // Regression: connected components of the binary mask merged them, and one cone lost its class.
    addCluster(cone(-0.1f, 6));
    addCluster(cone(0.12f, 6));
    draw(kBlue, -0.1f, 6);
    draw(kYellow, 0.12f, 6);
    for (bool use_instances : {true, false}) {
        const auto result = fuse(use_instances);
        ASSERT_EQ(result.cones.size(), 2u);
        EXPECT_EQ(result.cones[0].class_id, kBlue);
        EXPECT_EQ(result.cones[1].class_id, kYellow);
    }
}

TEST_F(Fusion, InstanceMaskSeparatesTouchingConesOfTheSameColour) {
    addCluster(cone(-0.1f, 6));
    addCluster(cone(0.12f, 6));
    draw(kBlue, -0.1f, 6);
    draw(kBlue, 0.12f, 6);
    EXPECT_EQ(fuse(true).count(ConeSource::kFused), 2);
}

TEST_F(Fusion, LidarConesSurviveWhenTheCameraSeesNothing) {
    // Regression: every cluster in the image was deleted when the mask was empty.
    addCluster(cone(0, 6));
    addCluster(cone(0, -6));
    const auto result = fuse();
    ASSERT_EQ(result.cones.size(), 2u);
    EXPECT_EQ(result.cones[0].class_id, kUnknown);
    EXPECT_TRUE(result.cones[0].in_fov);
    EXPECT_FALSE(result.cones[1].in_fov);

    const auto without_camera = engine.fuse(cone_points, clusters, obstacles, MaskSegmentation{}, Eigen::Isometry3d::Identity(), CameraModel{});
    EXPECT_EQ(without_camera.cones.size(), 2u);
}

TEST_F(Fusion, CameraOnlyConeIsPlacedWithTheObstaclePoints) {
    addObstacle(cone(0.5f, 7));
    addObstacle(cone(0.5f, 15));  // something behind it
    draw(kYellow, 0.5f, 7);
    const auto result = fuse();
    ASSERT_EQ(result.cones.size(), 1u);
    EXPECT_EQ(result.cones[0].source, ConeSource::kCameraOnly);
    EXPECT_NEAR(result.cones[0].position.x(), 0.5, 0.05);
    EXPECT_NEAR(result.cones[0].position.y(), 7.0, 0.05);
}

TEST_F(Fusion, SameConeIsNotPublishedTwice) {
    // Regression: a cluster projected beside the mask was published grey, next to the coloured camera-only cone.
    addCluster(cone(0.3f, 6));
    draw(kBlue, 0.3f, 6, 0.325f, 0.2f);
    addObstacle(cone(0.3f, 6));
    T.linear() = Eigen::AngleAxisd(0.012, Eigen::Vector3d::UnitY()).toRotationMatrix() * T.linear();  // calibration error
    const auto result = fuse();
    ASSERT_EQ(result.cones.size(), 1u);
    EXPECT_EQ(result.cones[0].class_id, kBlue);
}

TEST_F(Fusion, SizeUncertaintyGrowsWithTheDistance) {
    MaskObject object;
    object.class_id = kYellow;
    double last = 0.0;
    for (int height : {65, 32, 16, 13}) {
        object.box = cv::Rect(400, 200, height / 2, height);
        const SizeDepth size = FusionEngine::sizeDepth(object, semantic.size(), camera);
        EXPECT_NEAR(size.depth, 325.0 / height, 1e-6);
        EXPECT_GT(size.sigma / size.depth, last);
        last = size.sigma / size.depth;
    }
    EXPECT_NEAR(last, 0.08, 0.005);
    // Same cone in a mask at half the resolution
    object.box = cv::Rect(200, 100, 10, 16);
    EXPECT_NEAR(FusionEngine::sizeDepth(object, {480, 270}, camera).depth, 325.0 / 32, 1e-6);
}

TEST_F(Fusion, FarConeWithoutPointsIsPlacedByItsSize) {
    draw(kYellow, 1.5f, 22);
    const auto result = fuse();
    ASSERT_EQ(result.cones.size(), 1u);
    EXPECT_EQ(result.cones[0].source, ConeSource::kCameraSize);
    EXPECT_EQ(result.cones[0].class_id, kYellow);
    EXPECT_GT(result.cones[0].sigma_range, 1.0f);
    EXPECT_LT(result.cones[0].sigma_lateral, 0.1f);
    EXPECT_NEAR(result.cones[0].position.y(), 22, 3 * result.cones[0].sigma_range);
    EXPECT_EQ(result.count(ConeSource::kCameraOnly), 0);
}

TEST_F(Fusion, PartlyVisibleConesAreNotPlacedByTheirSize) {
    draw(kYellow, 1.5f, 40);                                          // too small
    semantic(cv::Rect(0, 200, 10, 30)) = kBlue;                       // cut by the image
    instance(cv::Rect(0, 200, 10, 30)) = ++instances;
    draw(kYellow, 0.02f, 18);                                         // hidden by the next one
    draw(kYellow, 0.1f, 14);
    const auto result = fuse();
    ASSERT_EQ(result.cones.size(), 1u);
    EXPECT_NEAR(result.cones[0].position.y(), 14, 2);
}

TEST_F(Fusion, SizePlacedConeJoinsTheClusterInTheSameDirection) {
    // The cluster is beside its mask, and 1.5 m closer than the size suggests: still the same cone
    addCluster(cone(1.5f * 18.5f / 20.0f - 0.10f, 18.5f, 0.12f));
    obstacles.clear();
    draw(kYellow, 1.5f, 20);
    const auto joined = fuse();
    ASSERT_EQ(joined.cones.size(), 1u);
    EXPECT_EQ(joined.cones[0].source, ConeSource::kFused);
    EXPECT_EQ(joined.cones[0].class_id, kYellow);
    EXPECT_NEAR(joined.cones[0].position.y(), 18.5, 0.01);  // the LiDAR position is kept
}

TEST_F(Fusion, SizePlacedConeDoesNotJoinItsNeighbour) {
    addCluster(cone(1.5f, 17));  // the previous cone of the same side of the track, missed by the camera
    draw(kYellow, 1.5f, 20);
    const auto result = fuse();
    ASSERT_EQ(result.cones.size(), 2u);
    EXPECT_EQ(result.count(ConeSource::kLidarOnly), 1);
    EXPECT_EQ(result.count(ConeSource::kCameraSize), 1);
}

TEST_F(Fusion, HeightOnlyPromotesToBigOrange) {
    // Regression: a big orange cone seen by few rings was downgraded to a standard one.
    addCluster(cone(-1, 6, 0.2f));
    draw(kBigOrange, -1, 6, 0.505f, 0.285f);
    addCluster(cone(1, 6, 0.5f));
    draw(kOrange, 1, 6, 0.505f, 0.285f);
    const auto result = fuse();
    ASSERT_EQ(result.cones.size(), 2u);
    EXPECT_EQ(result.cones[0].class_id, kBigOrange);
    EXPECT_EQ(result.cones[1].class_id, kBigOrange);
}

TEST(Statistics, RatiosNeverExceed100) {
    EXPECT_DOUBLE_EQ(FusionStatistics::fusedRatio(3, 5, 1), 75.0);
    EXPECT_DOUBLE_EQ(FusionStatistics::classifiedRatio(3, 5, 0), 100.0);
    EXPECT_DOUBLE_EQ(FusionStatistics::classifiedRatio(0, 0, 0), 0.0);
}

TEST(MessageCache, ClosestAndRestart) {
    MessageCache<std::shared_ptr<int>> cache(3);
    const int64_t s = 1000000000LL;
    for (int i = 0; i < 5; ++i) EXPECT_FALSE(cache.add(100 * s + i * s / 10, std::make_shared<int>(i)));
    EXPECT_EQ(*cache.closest(100 * s + 340000000, s), 3);
    EXPECT_EQ(*cache.closest(200 * s, 200 * s), 4);
    EXPECT_EQ(cache.closest(100 * s, s / 10), nullptr);  // evicted
    EXPECT_TRUE(cache.add(50 * s, std::make_shared<int>(9)));
    EXPECT_EQ(*cache.closest(50 * s, 0), 9);
    EXPECT_EQ(cache.closest(100 * s, 10 * s), nullptr);
}
