#!/usr/bin/env python3
import csv
import os
import sys

def main():
    try:
        import matplotlib.pyplot as plt
        import numpy as np
        import seaborn as sns
    except ImportError:
        print("Error: matplotlib, numpy, and seaborn are required to generate the plots.")
        print("Please run: pip install matplotlib numpy seaborn")
        sys.exit(1)

    csv_path = "fusion_performance_profile.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found in the current working directory.")
        print("Please run this script from the directory where the CSV was generated (usually the ROS execution directory).")
        sys.exit(1)

    # Read data
    lookup_tf = []
    conversions = []
    clustering_fuse = []
    camera_only_depth = []
    total = []

    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            lookup_tf.append(float(row['lookup_tf_ms']))
            conversions.append(float(row['conversions_ms']))
            clustering_fuse.append(float(row['clustering_fuse_ms']))
            camera_only_depth.append(float(row['camera_only_depth_ms']))
            total.append(float(row['total_ms']))

    # Warm-up filter: skip first 5 scans for statistical profiling
    if len(total) > 5:
        lookup_tf = lookup_tf[5:]
        conversions = conversions[5:]
        clustering_fuse = clustering_fuse[5:]
        camera_only_depth = camera_only_depth[5:]
        total = total[5:]

    n_frames = len(total)
    if n_frames == 0:
        print("Error: No data available in CSV after warm-up exclusion.")
        sys.exit(1)

    # Compute averages
    avg_lookup = np.mean(lookup_tf)
    avg_conv = np.mean(conversions)
    avg_fuse = np.mean(clustering_fuse)
    avg_cam = np.mean(camera_only_depth)
    
    # Compute 99th percentiles
    p99_lookup = np.percentile(lookup_tf, 99)
    p99_conv = np.percentile(conversions, 99)
    p99_fuse = np.percentile(clustering_fuse, 99)
    p99_cam = np.percentile(camera_only_depth, 99)

    # Compute total latencies (excluding HUD rendering)
    total_excl_hud = [
        lookup_tf[i] + conversions[i] + clustering_fuse[i] + camera_only_depth[i]
        for i in range(n_frames)
    ]
    avg_total = np.mean(total_excl_hud)
    p99_total = np.percentile(total_excl_hud, 99)

    print("================== FUSION PROFILE STATISTICS (Excl. HUD Render) ==================")
    print(f"  Lookup TF          | Average: {avg_lookup:6.2f} ms | P99: {p99_lookup:6.2f} ms")
    print(f"  Conversions & Pack | Average: {avg_conv:6.2f} ms | P99: {p99_conv:6.2f} ms")
    print(f"  Clustering & Fuse  | Average: {avg_fuse:6.2f} ms | P99: {p99_fuse:6.2f} ms")
    print(f"  Camera Depth       | Average: {avg_cam:6.2f} ms | P99: {p99_cam:6.2f} ms")
    print(f"----------------------------------------------------------------------------------")
    print(f"  TOTAL (excl. HUD)  | Average: {avg_total:6.2f} ms | P99: {p99_total:6.2f} ms")
    print("==================================================================================")

    # Query the 7-color HUSL palette from plot_metrics.py to align stage colors perfectly
    full_palette = sns.color_palette("husl", 7)
    colors = [
        full_palette[1],  # Lookup TF -> Orange (matches deskewing_ms)
        full_palette[0],  # Conversions & Pack -> Red/Pink (matches conversion_ms)
        full_palette[3],  # Clustering & voting -> Green (matches clustering_ms)
        full_palette[5]   # Camera Depth -> Blue (matches estimation_ms)
    ]

    # ------------------ GENERATE STACKED BAR CHART ------------------
    fig, ax = plt.subplots(figsize=(8, 7), dpi=100)
    
    stages = ['Lookup TF', 'Conversions & Pack', 'Clustering & voting', 'Camera Depth']
    
    # Data matrices for plotting
    avg_data = [avg_lookup, avg_conv, avg_fuse, avg_cam]
    p99_data = [p99_lookup, p99_conv, p99_fuse, p99_cam]
    
    x_positions = [0, 1.2]
    width = 0.5
    
    # Plotting stacks
    bottom_avg = 0
    bottom_p99 = 0
    
    for i in range(len(stages)):
        # Average stack segment
        rect_avg = ax.bar(x_positions[0], avg_data[i], width, bottom=bottom_avg, 
                          color=colors[i], edgecolor='black', alpha=0.95)
        # Add text label in the middle of average segment
        val_avg = avg_data[i]
        if val_avg > 0.04 * avg_total: # only show if segment is big enough
            ax.text(x_positions[0], bottom_avg + val_avg/2.0, f'{val_avg:.2f} ms', 
                    ha='center', va='center', fontsize=9, fontweight='bold', color='black')
        bottom_avg += val_avg
        
        # P99 stack segment
        rect_p99 = ax.bar(x_positions[1], p99_data[i], width, bottom=bottom_p99, 
                          color=colors[i], edgecolor='black', alpha=0.95)
        # Add text label in the middle of P99 segment
        val_p99 = p99_data[i]
        if val_p99 > 0.04 * p99_total: # only show if segment is big enough
            ax.text(x_positions[1], bottom_p99 + val_p99/2.0, f'{val_p99:.2f} ms', 
                    ha='center', va='center', fontsize=9, fontweight='bold', color='black')
        bottom_p99 += val_p99

    # Add total value labels on top of the bars
    ax.text(x_positions[0], avg_total + 0.02 * p99_total, f'Total: {avg_total:.2f} ms', 
            ha='center', va='bottom', fontsize=11, fontweight='bold', color='black')
    ax.text(x_positions[1], bottom_p99 + 0.02 * p99_total, f'Total: {p99_total:.2f} ms', 
            ha='center', va='bottom', fontsize=11, fontweight='bold', color='black')

    # Custom legend elements (placed in the upper left inside the plot)
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[j], edgecolor='black', label=stages[j]) for j in range(len(stages))]
    ax.legend(handles=legend_elements, loc='upper left', frameon=True, facecolor='white', framealpha=0.9)

    ax.set_title('Fusion Module Performance Profile', fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel('Processing Time (ms)', fontsize=11)
    ax.set_xticks(x_positions)
    ax.set_xticklabels(['Average Latency', '99th Percentile Latency'], fontsize=11, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3, linestyle=':')
    
    # Adjust y-limit to leave enough headroom for the legend and labels
    ax.set_ylim(0, max(bottom_p99, bottom_avg) * 1.35)
    
    plt.tight_layout()
    plot_output_path = "fusion_performance_profile.png"
    plt.savefig(plot_output_path, bbox_inches='tight')
    print(f"Successfully generated profile plot saved to '{plot_output_path}'")
    plt.close()

    # ------------------ GENERATE BOXPLOT CHART ------------------
    fig_box, ax_box = plt.subplots(figsize=(9, 7), dpi=100)
    
    boxplot_data = [lookup_tf, conversions, clustering_fuse, camera_only_depth, total_excl_hud]
    boxplot_labels = ['Lookup TF', 'Conversions & Pack', 'Clustering & voting', 'Camera Depth', 'Total']
    
    # Add a 5th color for the total (purple, Index 6 of HUSL-7)
    box_colors = colors + [full_palette[6]]
    
    # Draw boxplot
    bp = ax_box.boxplot(boxplot_data, patch_artist=True, labels=boxplot_labels, 
                        showfliers=True, widths=0.5,
                        medianprops=dict(color='black', linewidth=1.5),
                        boxprops=dict(linewidth=1.2),
                        whiskerprops=dict(linewidth=1.2),
                        capprops=dict(linewidth=1.2))
    
    # Color each box with its corresponding stage color
    for patch, color in zip(bp['boxes'], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor('black')
        
    # Customize flier points (outliers)
    for flier, color in zip(bp['fliers'], box_colors):
        flier.set(marker='o', markerfacecolor=color, alpha=0.4, markersize=4, markeredgecolor='black')

    ax_box.set_title('Fusion Module Latency Distribution', fontsize=14, fontweight='bold', pad=15)
    ax_box.set_ylabel('Processing Time (ms)', fontsize=11)
    ax_box.grid(True, axis='y', alpha=0.3, linestyle=':')
    
    ax_box.set_xticklabels(boxplot_labels, rotation=15, ha='right', fontsize=10, fontweight='bold')
    
    # Set y-limit with some padding above the highest point
    max_val = max([max(x) for x in boxplot_data])
    ax_box.set_ylim(0, max_val * 1.1)

    plt.tight_layout()
    boxplot_output_path = "fusion_performance_boxplot.png"
    plt.savefig(boxplot_output_path, bbox_inches='tight')
    print(f"Successfully generated boxplot saved to '{boxplot_output_path}'")
    plt.close()

if __name__ == '__main__':
    main()
