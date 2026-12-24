#include "fusion_statistics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

namespace fs_fusion {

namespace {

double mean(const std::vector<double>& v) {
    double sum = 0.0;
    for (double x : v) sum += x;
    return v.empty() ? 0.0 : sum / static_cast<double>(v.size());
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size())))];
}

} // namespace

double FusionStatistics::fusedRatio(int fused, int, int lidar_only) {
    return fused + lidar_only > 0 ? 100.0 * fused / (fused + lidar_only) : 0.0;
}

double FusionStatistics::classifiedRatio(int fused, int camera_only, int lidar_only) {
    const int total = fused + camera_only + lidar_only;
    return total > 0 ? 100.0 * (fused + camera_only) / total : 0.0;
}

void FusionStatistics::add(const FusionResult& result, const StageTimes& times) {
    frames_.push_back({times, result.count(ConeSource::kFused), result.count(ConeSource::kCameraOnly), result.count(ConeSource::kLidarOnly),
                       result.count(ConeSource::kCameraSize)});
    if (frames_.size() > kMaxFrames) frames_.pop_front();
}

std::string FusionStatistics::summary() const {
    std::vector<double> latency, fused_ratio, classified_ratio;
    int fused = 0, camera_only = 0, lidar_only = 0, camera_size = 0;
    // The first scans allocate the buffers
    const size_t skip = frames_.size() > 10 ? 5 : 0;
    for (size_t i = skip; i < frames_.size(); ++i) {
        const Frame& f = frames_[i];
        latency.push_back(f.times.total() - f.times.render);
        fused += f.fused;
        camera_only += f.camera_only;
        lidar_only += f.lidar_only;
        camera_size += f.camera_size;
        if (f.fused + f.lidar_only > 0) fused_ratio.push_back(fusedRatio(f.fused, f.camera_only, f.lidar_only));
        if (f.fused + f.camera_only + f.lidar_only > 0) classified_ratio.push_back(classifiedRatio(f.fused, f.camera_only, f.lidar_only));
    }
    if (latency.empty()) return "No scans processed.";

    const double n = static_cast<double>(latency.size());
    char text[1024];
    std::snprintf(text, sizeof(text),
        "%zu scans\n"
        "  Latency without rendering: mean %.2f ms, P50 %.2f ms, P99 %.2f ms\n"
        "  Cones in view per scan: %.2f fused, %.2f camera-only, %.2f LiDAR-only, plus %.2f placed by size\n"
        "  Fused / LiDAR cones in view: mean %.1f%%, P10 %.1f%%, P50 %.1f%% (%zu scans)\n"
        "  Classified / cones in view:  mean %.1f%%, P10 %.1f%%, P50 %.1f%% (%zu scans)",
        latency.size(), mean(latency), percentile(latency, 0.5), percentile(latency, 0.99),
        fused / n, camera_only / n, lidar_only / n, camera_size / n,
        mean(fused_ratio), percentile(fused_ratio, 0.1), percentile(fused_ratio, 0.5), fused_ratio.size(),
        mean(classified_ratio), percentile(classified_ratio, 0.1), percentile(classified_ratio, 0.5), classified_ratio.size());
    return text;
}

bool FusionStatistics::saveCsv(const std::string& path) const {
    std::ofstream out(path);
    out << "lookup_tf_ms,conversions_ms,fusion_ms,render_hud_ms,total_ms,fused,camera_only,lidar_only,camera_size\n";
    for (const auto& f : frames_) {
        out << f.times.tf << ',' << f.times.conversions << ',' << f.times.fusion << ',' << f.times.render << ','
            << f.times.total() << ',' << f.fused << ',' << f.camera_only << ',' << f.lidar_only << ',' << f.camera_size << '\n';
    }
    return out.good();
}

} // namespace fs_fusion
