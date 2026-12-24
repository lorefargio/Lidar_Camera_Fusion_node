#include "fusion_engine.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>

namespace fs_fusion {

namespace {

constexpr float kBigOrangeMinHeight = 0.38f;  // (m) a standard cone is 0.325 m high, a big one 0.505 m
constexpr double kTallestCone = 0.55;         // (m) with some margin

double physicalHeight(uint8_t class_id) {
    if (class_id == kBigOrange) return 0.505;
    if (class_id == kKnockedOver) return 0.228;  // lying on its side: the width of the base
    return 0.325;
}

/// Label at a pixel, or the closest one within 2 pixels to absorb small calibration errors.
int labelNear(const cv::Mat& labels, int u, int v) {
    if (u >= 0 && u < labels.cols && v >= 0 && v < labels.rows && labels.at<int>(v, u) > 0) return labels.at<int>(v, u);
    int best = 0, best_distance = 9;
    for (int y = std::max(0, v - 2); y <= std::min(labels.rows - 1, v + 2); ++y) {
        for (int x = std::max(0, u - 2); x <= std::min(labels.cols - 1, u + 2); ++x) {
            const int distance = (x - u) * (x - u) + (y - v) * (y - v);
            if (distance < best_distance && labels.at<int>(y, x) > 0) {
                best_distance = distance;
                best = labels.at<int>(y, x);
            }
        }
    }
    return best;
}

/// Same cone as a LiDAR cluster: the direction is accurate, the distance only as much as its sigma.
/// Returns the squared normalised distance, or infinity.
float visualMatch(const ConeDetection& visual, const ConeDetection& cluster) {
    const Eigen::Vector2f ray = visual.position.head<2>().normalized();
    const Eigen::Vector2f d = (cluster.position - visual.position).head<2>();
    const float along = d.dot(ray) / visual.sigma_range;
    const float across = (d.x() * ray.y() - d.y() * ray.x()) / std::max(visual.sigma_lateral, 0.05f);
    const bool same = std::abs(along) <= 3.0f && std::abs(across) <= 3.0f;
    return same ? along * along + across * across : std::numeric_limits<float>::infinity();
}

float horizontalDistance(const ConeDetection& a, const ConeDetection& b) {
    return (a.position - b.position).head<2>().norm();
}

} // namespace

int FusionResult::count(ConeSource source, bool only_in_fov) const {
    return static_cast<int>(std::count_if(cones.begin(), cones.end(), [&](const ConeDetection& c) {
        return c.source == source && (c.in_fov || !only_in_fov);
    }));
}

MaskSegmentation FusionEngine::segment(const cv::Mat& semantic, const cv::Mat& instance) const {
    MaskSegmentation out;
    out.labels = cv::Mat::zeros(semantic.size(), CV_32S);
    const bool instances = !instance.empty() && instance.size() == semantic.size();

    // 1. Raw labels: detections, or connected components of each class
    cv::Mat raw = cv::Mat::zeros(semantic.size(), CV_32S);
    int raw_count = 1;
    if (instances) {
        instance.convertTo(raw, CV_32S);
        raw_count = 256;
    } else {
        double max_class = 0;
        cv::minMaxLoc(semantic, nullptr, &max_class);
        for (int class_id = 1; class_id <= static_cast<int>(max_class); ++class_id) {
            cv::Mat components;
            const cv::Mat of_class = semantic == class_id;
            const int n = cv::connectedComponents(of_class, components);
            components += raw_count - 1;
            components.copyTo(raw, of_class);
            raw_count += n - 1;
        }
    }

    // 2. One pass over the pixels for area, box, centroid and class votes
    struct Accumulator {
        int area = 0, left = INT_MAX, top = INT_MAX, right = -1, bottom = -1;
        double sum_u = 0, sum_v = 0;
        std::array<int, 256> votes{};
    };
    std::vector<Accumulator> accumulators(raw_count);
    for (int v = 0; v < raw.rows; ++v) {
        const int* row = raw.ptr<int>(v);
        const uint8_t* classes = semantic.ptr<uint8_t>(v);
        for (int u = 0; u < raw.cols; ++u) {
            if (row[u] == 0 || classes[u] == 0) continue;
            Accumulator& a = accumulators[row[u]];
            ++a.area;
            a.left = std::min(a.left, u);
            a.right = std::max(a.right, u);
            a.top = std::min(a.top, v);
            a.bottom = v;
            a.sum_u += u;
            a.sum_v += v;
            ++a.votes[classes[u]];
        }
    }

    // 3. Keep the objects that are large enough
    std::vector<int> remap(raw_count, 0);
    for (int i = 1; i < raw_count; ++i) {
        const Accumulator& a = accumulators[i];
        if (a.area < config_.min_mask_area) continue;
        MaskObject object;
        object.class_id = static_cast<uint8_t>(std::max_element(a.votes.begin(), a.votes.end()) - a.votes.begin());
        object.area = a.area;
        object.box = cv::Rect(a.left, a.top, a.right - a.left + 1, a.bottom - a.top + 1);
        object.centroid = cv::Point2d(a.sum_u / a.area, a.sum_v / a.area);
        remap[i] = static_cast<int>(out.objects.size());
        out.objects.push_back(object);
    }
    for (int v = 0; v < raw.rows; ++v) {
        const int* from = raw.ptr<int>(v);
        const uint8_t* classes = semantic.ptr<uint8_t>(v);
        int* to = out.labels.ptr<int>(v);
        for (int u = 0; u < raw.cols; ++u) {
            if (from[u] != 0 && classes[u] != 0) to[u] = remap[from[u]];
        }
    }
    return out;
}

FusionEngine::Match FusionEngine::matchCluster(const Cloud& cloud, const std::vector<int>& indices, const MaskSegmentation& mask,
                                               const Eigen::Isometry3d& T_camera_lidar, const CameraModel& camera) const {
    const double scale_x = static_cast<double>(mask.labels.cols) / camera.width;
    const double scale_y = static_cast<double>(mask.labels.rows) / camera.height;

    Match match;
    std::map<int, int> votes;
    float low = std::numeric_limits<float>::max(), high = -low;
    for (int i : indices) {
        const auto& point = cloud.points[i];
        low = std::min(low, point.z);
        high = std::max(high, point.z);
        const Eigen::Vector3d p = T_camera_lidar * point.getVector3fMap().cast<double>();
        match.depth += p.z() / static_cast<double>(indices.size());
        Eigen::Vector2d uv;
        if (!camera.project(p, uv)) continue;
        const int label = labelNear(mask.labels, static_cast<int>(uv.x() * scale_x), static_cast<int>(uv.y() * scale_y));
        if (label == 0) continue;
        // A cone cannot look taller than the tallest one at that distance: the point is in the background
        const double pixel_height = mask.objects[label].box.height / scale_y;
        if (p.z() <= kTallestCone * camera.P(1, 1) / pixel_height + 2.0) ++votes[label];
    }
    match.height = high - low;

    int total = 0, best = 0;
    for (const auto& [label, count] : votes) {
        total += count;
        if (count > best) {
            best = count;
            match.object = label;
        }
    }
    match.overlap = static_cast<double>(total) / static_cast<double>(indices.size());
    if (match.overlap < config_.min_overlap) match.object = 0;
    else match.overlap = static_cast<double>(best) / static_cast<double>(indices.size());
    return match;
}

FusionResult FusionEngine::fuse(const Cloud& cone_points, const std::vector<std::vector<int>>& clusters, const Cloud& obstacles,
                                const MaskSegmentation& mask, const Eigen::Isometry3d& T_camera_lidar, const CameraModel& camera) const {
    FusionResult result;
    std::vector<Match> matches;
    std::vector<int> owner(mask.objects.size(), -1);  // closest cluster of each camera object

    // 1. LiDAR clusters. A cluster without a camera match is kept: the camera may have missed the cone.
    for (const auto& indices : clusters) {
        if (indices.empty()) continue;
        ConeDetection cone;
        for (int i : indices) cone.position += cone_points.points[i].getVector3fMap();
        cone.position /= static_cast<float>(indices.size());
        Eigen::Vector2d uv;
        cone.in_fov = camera.project(T_camera_lidar * cone.position.cast<double>(), uv);

        const Match match = cone.in_fov ? matchCluster(cone_points, indices, mask, T_camera_lidar, camera) : Match{};
        const int k = static_cast<int>(result.cones.size());
        if (match.object > 0 && (owner[match.object] < 0 || match.depth < matches[owner[match.object]].depth)) owner[match.object] = k;
        matches.push_back(match);
        result.cones.push_back(cone);
    }

    // 2. One cluster per camera object
    std::vector<bool> matched(mask.objects.size(), false);
    for (size_t object = 1; object < mask.objects.size(); ++object) {
        if (owner[object] < 0) continue;
        ConeDetection& cone = result.cones[owner[object]];
        const Match& match = matches[owner[object]];
        cone.object = static_cast<int>(object);
        cone.source = ConeSource::kFused;
        cone.confidence = static_cast<float>(match.overlap);
        cone.class_id = mask.objects[object].class_id;
        // The LiDAR height can only promote: it is underestimated on far or occluded cones
        if (cone.class_id == kOrange && match.height > kBigOrangeMinHeight) cone.class_id = kBigOrange;
        matched[object] = true;
    }

    // 3. Camera objects without a cluster
    for (ConeDetection cone : cameraOnlyCones(obstacles, matched, mask, T_camera_lidar, camera)) {
        const auto classify = [&cone](ConeDetection& cluster) {
            cluster.class_id = cone.class_id;
            cluster.confidence = cone.confidence;
            cluster.object = cone.object;
            cluster.source = ConeSource::kFused;
        };
        if (cone.source == ConeSource::kCameraSize) {
            ConeDetection* best = nullptr;
            for (auto& other : result.cones) {
                if (other.source != ConeSource::kLidarOnly || !other.in_fov || !std::isfinite(visualMatch(cone, other))) continue;
                if (!best || visualMatch(cone, other) < visualMatch(cone, *best)) best = &other;
            }
            if (best) classify(*best);
            else result.cones.push_back(cone);
            continue;
        }
        // The same cone may already be there as an unclassified cluster
        ConeDetection* closest = nullptr;
        for (auto& other : result.cones) {
            if (!closest || horizontalDistance(other, cone) < horizontalDistance(*closest, cone)) closest = &other;
        }
        if (closest && horizontalDistance(*closest, cone) < config_.merge_distance) {
            if (closest->source == ConeSource::kLidarOnly) {
                classify(*closest);
                continue;
            }
            // A second detection on the same cone, not another cone of a gate
            if (horizontalDistance(*closest, cone) < 0.25f) continue;
        }
        result.cones.push_back(cone);
    }
    return result;
}

SizeDepth FusionEngine::sizeDepth(const MaskObject& object, const cv::Size& mask_size, const CameraModel& camera) {
    const double scale_y = static_cast<double>(mask_size.height) / camera.height;
    const double height = object.box.height;
    const double depth = physicalHeight(object.class_id) * camera.P(1, 1) * scale_y / height;
    // The height of a fallen cone also depends on how it lies
    const double model = object.class_id == kKnockedOver ? 0.05 : 0.02;
    return {depth, depth * std::hypot(model, 1.0 / height)};
}

bool FusionEngine::fullyVisible(size_t object, const MaskSegmentation& mask) const {
    const cv::Rect& box = mask.objects[object].box;
    if (box.x <= 1 || box.y <= 1 || box.br().x >= mask.labels.cols - 1 || box.br().y >= mask.labels.rows - 1) return false;
    // A cone whose base is lower in the image is closer, and hides the ones it touches
    const cv::Rect around(box.x - 2, box.y - 2, box.width + 4, box.height + 4);
    for (size_t i = 1; i < mask.objects.size(); ++i) {
        const cv::Rect& other = mask.objects[i].box;
        if (i != object && (around & other).area() > 0 && other.br().y >= box.br().y) return false;
    }
    return true;
}

std::vector<ConeDetection> FusionEngine::cameraOnlyCones(const Cloud& obstacles, const std::vector<bool>& matched, const MaskSegmentation& mask,
                                                         const Eigen::Isometry3d& T_camera_lidar, const CameraModel& camera) const {
    std::vector<ConeDetection> cones;
    const double scale_x = static_cast<double>(mask.labels.cols) / camera.width;
    const double scale_y = static_cast<double>(mask.labels.rows) / camera.height;

    std::vector<std::vector<double>> depths(mask.objects.size());
    for (const auto& point : obstacles.points) {
        const Eigen::Vector3d p = T_camera_lidar * point.getVector3fMap().cast<double>();
        Eigen::Vector2d uv;
        if (!p.allFinite() || p.z() > config_.max_depth || !camera.project(p, uv)) continue;
        const int label = mask.labels.at<int>(static_cast<int>(uv.y() * scale_y), static_cast<int>(uv.x() * scale_x));
        if (label > 0 && !matched[label]) depths[label].push_back(p.z());
    }

    for (size_t i = 1; i < mask.objects.size(); ++i) {
        auto& values = depths[i];
        if (matched[i]) continue;
        const MaskObject& object = mask.objects[i];
        const SizeDepth expected = sizeDepth(object, mask.labels.size(), camera);

        // Points at different depths are different surfaces: take the one that agrees with the size of the cone
        std::sort(values.begin(), values.end());
        double best_depth = 0.0, best_error = std::max(config_.camera_depth_coherence_tol, 4.0 * expected.sigma / expected.depth);
        for (size_t begin = 0, end = 1; begin < values.size(); begin = end++) {
            while (end < values.size() && values[end] - values[end - 1] <= config_.camera_depth_clustering_tol) ++end;
            const double depth = values[begin + (end - begin) / 2];
            const double error = std::abs(depth - expected.depth) / expected.depth;
            if (error <= best_error) {
                best_error = error;
                best_depth = depth;
            }
        }

        ConeDetection cone;
        if (best_depth > 0.0) {
            cone.source = ConeSource::kCameraOnly;
            cone.confidence = static_cast<float>(1.0 - best_error);
            cone.sigma_range = 0.05f;
        } else {
            if (expected.depth > config_.max_visual_depth || object.box.height < config_.min_visual_height || !fullyVisible(i, mask)) continue;
            best_depth = expected.depth;
            cone.source = ConeSource::kCameraSize;
            cone.confidence = static_cast<float>(1.0 - expected.sigma / expected.depth);
            cone.sigma_range = static_cast<float>(expected.sigma);
        }
        cone.sigma_lateral = static_cast<float>(std::hypot(0.03, 1.5 * best_depth / (camera.P(0, 0) * scale_x)));  // 1.5 pixels
        const Eigen::Vector2d uv((object.centroid.x + 0.5) / scale_x, (object.centroid.y + 0.5) / scale_y);
        cone.position = (T_camera_lidar.inverse() * camera.backProject(uv, best_depth)).cast<float>();
        cone.class_id = object.class_id;
        cone.in_fov = true;
        cone.object = static_cast<int>(i);
        cones.push_back(cone);
    }
    return cones;
}

} // namespace fs_fusion
