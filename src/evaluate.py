"""
Evaluation utilities for Transformer IMU velocity estimation
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def compute_velocity_errors(predictions, ground_truth):
    """
    Compute velocity prediction errors
    
    Args:
        predictions: Predicted velocities [N, 2]
        ground_truth: Ground truth velocities [N, 2]
        
    Returns:
        dict: Error metrics
    """
    # Component-wise errors
    err_fwd = np.abs(predictions[:, 0] - ground_truth[:, 0])
    err_lft = np.abs(predictions[:, 1] - ground_truth[:, 1])
    
    # Magnitude error
    err_vel = np.linalg.norm(predictions - ground_truth, axis=1)
    
    # R² scores
    r2_fwd = r2_score(ground_truth[:, 0], predictions[:, 0])
    r2_lft = r2_score(ground_truth[:, 1], predictions[:, 1])
    
    # MSE and MAE
    mse_fwd = mean_squared_error(ground_truth[:, 0], predictions[:, 0])
    mse_lft = mean_squared_error(ground_truth[:, 1], predictions[:, 1])
    mae_fwd = mean_absolute_error(ground_truth[:, 0], predictions[:, 0])
    mae_lft = mean_absolute_error(ground_truth[:, 1], predictions[:, 1])
    
    return {
        'err_fwd': err_fwd,
        'err_lft': err_lft,
        'err_vel': err_vel,
        'r2_fwd': r2_fwd,
        'r2_lft': r2_lft,
        'mse_fwd': mse_fwd,
        'mse_lft': mse_lft,
        'mae_fwd': mae_fwd,
        'mae_lft': mae_lft
    }


def compute_trajectory_errors(path_pred, path_gt):
    """
    Compute trajectory integration errors
    
    Args:
        path_pred: Predicted trajectory [N, 2]
        path_gt: Ground truth trajectory [N, 2]
        
    Returns:
        dict: Trajectory error metrics
    """
    # Position errors
    err_pos = np.linalg.norm(path_pred - path_gt, axis=1)
    
    # Loop closure error
    loop_error = np.linalg.norm(path_pred[-1] - path_pred[0])
    
    # Final drift
    final_drift = err_pos[-1]
    
    # Drift rate (m per meter traveled)
    total_distance = np.sum(np.linalg.norm(np.diff(path_gt, axis=0), axis=1))
    drift_rate = err_pos[-1] / total_distance if total_distance > 0 else 0
    
    return {
        'err_pos': err_pos,
        'loop_error': loop_error,
        'final_drift': final_drift,
        'drift_rate': drift_rate,
        'total_distance': total_distance
    }


def compute_raw_imu_baseline(acc_raw, dt, window_size, stride, num_predictions):
    """
    Compute raw IMU integration baseline for comparison
    
    Args:
        acc_raw: Raw acceleration data [N, 3]
        dt: Time step
        window_size: Window size for downsampling
        stride: Stride for downsampling
        num_predictions: Number of predicted samples
        
    Returns:
        Downsampled raw velocity integration [M, 3]
    """
    # Remove bias
    acc_detrend = acc_raw - np.mean(acc_raw, axis=0)
    
    # Integrate to velocity
    vel_raw_full = np.cumsum(acc_detrend, axis=0) * dt
    
    # Downsample to match predictions
    vel_raw_plot = vel_raw_full[window_size::stride, :]
    len_plot = min(len(vel_raw_plot), num_predictions)
    
    return vel_raw_plot[:len_plot]


def print_evaluation_report(vel_errors, traj_errors, split_idx=None):
    """
    Print comprehensive evaluation report
    
    Args:
        vel_errors: Dictionary from compute_velocity_errors()
        traj_errors: Dictionary from compute_trajectory_errors()
        split_idx: Train/test split index (optional)
    """
    print('\n' + '='*80)
    print('PERFORMANCE EVALUATION REPORT')
    print('='*80)
    
    # Velocity errors
    print('\n1. VELOCITY PREDICTION ERRORS')
    print('-'*80)
    print(f"  Overall Magnitude Error:")
    print(f"    Mean:      {vel_errors['err_vel'].mean():.4f} m/s")
    print(f"    Std:       {vel_errors['err_vel'].std():.4f} m/s")
    print(f"    Median:    {np.median(vel_errors['err_vel']):.4f} m/s")
    print(f"    Max:       {vel_errors['err_vel'].max():.4f} m/s")
    print(f"    Min:       {vel_errors['err_vel'].min():.4f} m/s")
    
    print(f"\n  Forward Component:")
    print(f"    MAE:       {vel_errors['mae_fwd']:.4f} m/s")
    print(f"    MSE:       {vel_errors['mse_fwd']:.6f}")
    print(f"    RMSE:      {np.sqrt(vel_errors['mse_fwd']):.4f} m/s")
    print(f"    R²:        {vel_errors['r2_fwd']:.4f}")
    
    print(f"\n  Lateral Component:")
    print(f"    MAE:       {vel_errors['mae_lft']:.4f} m/s")
    print(f"    MSE:       {vel_errors['mse_lft']:.6f}")
    print(f"    RMSE:      {np.sqrt(vel_errors['mse_lft']):.4f} m/s")
    print(f"    R²:        {vel_errors['r2_lft']:.4f}")
    
    # Trajectory errors
    print('\n2. TRAJECTORY INTEGRATION ERRORS')
    print('-'*80)
    print(f"  Position Drift:")
    print(f"    Mean:      {traj_errors['err_pos'].mean():.2f} m")
    print(f"    Std:       {traj_errors['err_pos'].std():.2f} m")
    print(f"    Median:    {np.median(traj_errors['err_pos']):.2f} m")
    print(f"    Max:       {traj_errors['err_pos'].max():.2f} m")
    print(f"    Final:     {traj_errors['final_drift']:.2f} m")
    
    print(f"\n  Loop Closure Error:  {traj_errors['loop_error']:.2f} m")
    print(f"  Total Distance:      {traj_errors['total_distance']:.2f} m")
    print(f"  Drift Rate:          {traj_errors['drift_rate']*100:.3f}%")
    
    # Train/Test split analysis
    if split_idx is not None:
        err_pos = traj_errors['err_pos']
        print('\n3. TRAIN/TEST SPLIT ANALYSIS')
        print('-'*80)
        print(f"  Training Set (0-{split_idx}):")
        print(f"    Mean Error:  {err_pos[:split_idx].mean():.2f} m")
        print(f"    Final Error: {err_pos[split_idx-1]:.2f} m")
        print(f"  Testing Set ({split_idx}-{len(err_pos)}):")
        print(f"    Mean Error:  {err_pos[split_idx:].mean():.2f} m")
        print(f"    Final Error: {err_pos[-1]:.2f} m")
    
    print('='*80 + '\n')


def plot_comprehensive_evaluation(window_data, predictions, vel_errors, 
                                   traj_errors, heading, dt, 
                                   acc_raw=None, t_raw=None,
                                   save_prefix='eval'):
    """
    Generate comprehensive evaluation plots
    
    Args:
        window_data: Dictionary from build_sliding_windows()
        predictions: Full predictions array [N, 2]
        vel_errors: Dictionary from compute_velocity_errors()
        traj_errors: Dictionary from compute_trajectory_errors()
        heading: Heading angles [N]
        dt: Time step
        acc_raw: Raw acceleration for comparison (optional)
        t_raw: Raw time stamps (optional)
        save_prefix: Prefix for saved figures
    """
    # Color scheme
    C_GT = '#2E7D32'
    C_TRAIN = '#1976D2'
    C_TEST = '#D32F2F'
    C_RAW = '#F57C00'
    C_START = '#388E3C'
    C_END = '#7B1FA2'
    
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.size': 10,
        'figure.dpi': 100,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'lines.linewidth': 2
    })
    
    split = window_data['split_idx']
    Y_gt = window_data['Y_full']
    
    # Compute trajectories
    path_pred, path_gt = _integrate_trajectories(predictions, Y_gt, heading, dt)
    err_pos = traj_errors['err_pos']
    
    # ========== Figure 1: Main Evaluation Panel (6 subplots) ==========
    fig1 = plt.figure(figsize=(18, 12))
    fig1.suptitle('Transformer IMU Velocity Estimation - Comprehensive Evaluation', 
                  fontsize=16, fontweight='bold')
    
    # 1.1 Trajectory Comparison
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(path_gt[:, 1], path_gt[:, 0], color=C_GT, linewidth=3, 
             label='Ground Truth', alpha=0.9)
    ax1.plot(path_pred[:split, 1], path_pred[:split, 0], color=C_TRAIN, 
             linewidth=2, label='Train Prediction', alpha=0.8)
    ax1.plot(path_pred[split:, 1], path_pred[split:, 0], color=C_TEST, 
             linewidth=2, label='Test Prediction', alpha=0.8)
    ax1.scatter(path_pred[0, 1], path_pred[0, 0], c=C_START, s=150, marker='o', 
                edgecolors='white', linewidths=2, label='Start', zorder=5)
    ax1.scatter(path_pred[-1, 1], path_pred[-1, 0], c=C_END, s=150, marker='s', 
                edgecolors='white', linewidths=2, label='End', zorder=5)
    ax1.set_xlabel('East (m)', fontweight='bold')
    ax1.set_ylabel('North (m)', fontweight='bold')
    ax1.set_title('Trajectory Comparison', fontweight='bold', fontsize=12)
    ax1.legend(loc='best', framealpha=0.9, fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.axis('equal')
    ax1.text(0.02, 0.98, f"Loop Error: {traj_errors['loop_error']:.1f}m", 
            transform=ax1.transAxes, va='top', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # 1.2 Position Error Time Series
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(err_pos, color=C_TEST, linewidth=2)
    ax2.fill_between(range(len(err_pos)), 0, err_pos, color=C_TEST, alpha=0.3)
    ax2.axvline(split, color=C_TRAIN, linestyle='--', linewidth=2, 
                label='Train/Test Split', alpha=0.7)
    ax2.axhline(err_pos.mean(), color='darkred', linestyle=':', linewidth=2, 
                label=f'Mean: {err_pos.mean():.1f}m', alpha=0.8)
    ax2.set_xlabel('Sample Index', fontweight='bold')
    ax2.set_ylabel('Position Error (m)', fontweight='bold')
    ax2.set_title('Position Drift Over Time', fontweight='bold', fontsize=12)
    ax2.legend(loc='best', framealpha=0.9, fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # 1.3 Velocity Error Time Series
    ax3 = plt.subplot(2, 3, 3)
    err_vel = vel_errors['err_vel']
    ax3.plot(err_vel, color=C_TRAIN, linewidth=2)
    ax3.fill_between(range(len(err_vel)), 0, err_vel, color=C_TRAIN, alpha=0.3)
    ax3.axvline(split, color=C_TEST, linestyle='--', linewidth=2, 
                label='Train/Test Split', alpha=0.7)
    ax3.axhline(err_vel.mean(), color='darkgreen', linestyle=':', linewidth=2, 
                label=f'Mean: {err_vel.mean():.3f}m/s', alpha=0.8)
    ax3.set_xlabel('Sample Index', fontweight='bold')
    ax3.set_ylabel('Velocity Error (m/s)', fontweight='bold')
    ax3.set_title('Velocity Prediction Error', fontweight='bold', fontsize=12)
    ax3.legend(loc='best', framealpha=0.9, fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # 1.4 Error Distribution Histogram
    ax4 = plt.subplot(2, 3, 4)
    ax4.hist(err_pos, bins=60, color=C_TRAIN, alpha=0.7, 
             edgecolor='black', linewidth=1)
    ax4.axvline(err_pos.mean(), color='red', linestyle='--', linewidth=2.5, 
                label=f'Mean: {err_pos.mean():.1f}m')
    ax4.axvline(np.median(err_pos), color='orange', linestyle='--', linewidth=2.5, 
                label=f'Median: {np.median(err_pos):.1f}m')
    ax4.set_xlabel('Position Error (m)', fontweight='bold')
    ax4.set_ylabel('Frequency', fontweight='bold')
    ax4.set_title('Error Distribution', fontweight='bold', fontsize=12)
    ax4.legend(loc='best', framealpha=0.9, fontsize=9)
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 1.5 Error Heatmap on Trajectory
    ax5 = plt.subplot(2, 3, 5)
    scatter = ax5.scatter(path_pred[:, 1], path_pred[:, 0], c=err_pos, 
                          cmap='hot', s=20, alpha=0.7)
    ax5.plot(path_gt[:, 1], path_gt[:, 0], color=C_GT, linestyle='--', 
             linewidth=1.5, alpha=0.5, label='Ground Truth')
    cbar = plt.colorbar(scatter, ax=ax5)
    cbar.set_label('Position Error (m)', fontweight='bold')
    ax5.set_xlabel('East (m)', fontweight='bold')
    ax5.set_ylabel('North (m)', fontweight='bold')
    ax5.set_title('Error Heatmap on Trajectory', fontweight='bold', fontsize=12)
    ax5.legend(loc='best', framealpha=0.9, fontsize=9)
    ax5.axis('equal')
    ax5.grid(True, alpha=0.3)
    
    # 1.6 Error Statistics Bar Chart
    ax6 = plt.subplot(2, 3, 6)
    metrics = {
        'Mean': err_pos.mean(),
        'Std': err_pos.std(),
        'Max': err_pos.max(),
        'Final': err_pos[-1]
    }
    bars = ax6.bar(metrics.keys(), metrics.values(), 
                   color=[C_TRAIN, C_TEST, C_RAW, C_END], alpha=0.7)
    ax6.set_ylabel('Position Error (m)', fontweight='bold')
    ax6.set_title('Error Statistics', fontweight='bold', fontsize=12)
    ax6.grid(True, axis='y', alpha=0.3)
    for bar, val in zip(bars, metrics.values()):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2, height, f'{val:.1f}m', 
                 ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(f'{save_prefix}_main.png', dpi=300, bbox_inches='tight')
    print(f'    Saved: {save_prefix}_main.png')
    
    # ========== Figure 2: Velocity Details ==========
    fig2 = plt.figure(figsize=(16, 10))
    fig2.suptitle('Velocity Prediction Detailed Analysis', fontsize=16, fontweight='bold')
    
    idx_test = np.arange(split, min(split + 1500, len(predictions)))
    
    ax1 = plt.subplot(3, 1, 1)
    ax1.plot(Y_gt[idx_test, 0], color=C_GT, linewidth=3, 
             label='Ground Truth', alpha=0.9, zorder=2)
    ax1.plot(predictions[idx_test, 0], color=C_TEST, linewidth=2, 
             label='Transformer Prediction', alpha=0.8, zorder=3)
    ax1.fill_between(range(len(idx_test)), Y_gt[idx_test, 0], predictions[idx_test, 0],
                     color='gray', alpha=0.2, label='Error Region')
    ax1.set_ylabel('Velocity (m/s)', fontweight='bold')
    ax1.set_title('Forward Velocity (Test Set)', fontweight='bold', fontsize=12)
    ax1.legend(loc='best', framealpha=0.9, fontsize=10, ncol=3)
    ax1.grid(True, alpha=0.3)
    
    ax2 = plt.subplot(3, 1, 2)
    ax2.plot(Y_gt[idx_test, 1], color=C_GT, linewidth=3, 
             label='Ground Truth', alpha=0.9, zorder=2)
    ax2.plot(predictions[idx_test, 1], color=C_TRAIN, linewidth=2, 
             label='Transformer Prediction', alpha=0.8, zorder=3)
    ax2.fill_between(range(len(idx_test)), Y_gt[idx_test, 1], predictions[idx_test, 1],
                     color='gray', alpha=0.2, label='Error Region')
    ax2.set_ylabel('Velocity (m/s)', fontweight='bold')
    ax2.set_title('Lateral Velocity (Test Set)', fontweight='bold', fontsize=12)
    ax2.legend(loc='best', framealpha=0.9, fontsize=10, ncol=3)
    ax2.grid(True, alpha=0.3)
    
    ax3 = plt.subplot(3, 1, 3)
    err_fwd = vel_errors['err_fwd']
    err_lft = vel_errors['err_lft']
    ax3.plot(err_fwd, color=C_TEST, label='Forward Error', alpha=0.8, linewidth=2)
    ax3.plot(err_lft, color=C_TRAIN, label='Lateral Error', alpha=0.8, linewidth=2)
    ax3.fill_between(range(len(err_fwd)), 0, err_fwd, color=C_TEST, alpha=0.2)
    ax3.fill_between(range(len(err_lft)), 0, err_lft, color=C_TRAIN, alpha=0.2)
    ax3.set_xlabel('Sample Index', fontweight='bold')
    ax3.set_ylabel('Absolute Error (m/s)', fontweight='bold')
    ax3.set_title('Velocity Component Errors', fontweight='bold', fontsize=12)
    ax3.legend(loc='best', framealpha=0.9, fontsize=10)
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_prefix}_velocity.png', dpi=300, bbox_inches='tight')
    print(f'    Saved: {save_prefix}_velocity.png')
    
    # ========== Figure 3: Scatter Plot ==========
    fig3 = plt.figure(figsize=(10, 10))
    ax = fig3.add_subplot(111)
    
    ax.scatter(Y_gt[:, 0], predictions[:, 0], alpha=0.5, s=15, c=C_TEST, 
               label='Forward Velocity', edgecolors='none')
    ax.scatter(Y_gt[:, 1], predictions[:, 1], alpha=0.5, s=15, c=C_TRAIN, 
               label='Lateral Velocity', edgecolors='none')
    
    min_val = min(Y_gt.min(), predictions.min())
    max_val = max(Y_gt.max(), predictions.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=3, 
            label='Perfect Prediction', alpha=0.8)
    
    ax.set_xlabel('Ground Truth Velocity (m/s)', fontweight='bold', fontsize=12)
    ax.set_ylabel('Predicted Velocity (m/s)', fontweight='bold', fontsize=12)
    ax.set_title('Prediction Accuracy Scatter Plot', fontweight='bold', fontsize=14)
    ax.legend(loc='best', framealpha=0.9, fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    
    r2_fwd = vel_errors['r2_fwd']
    r2_lft = vel_errors['r2_lft']
    ax.text(0.05, 0.95, f'R² (Forward): {r2_fwd:.4f}\nR² (Lateral): {r2_lft:.4f}', 
            transform=ax.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(f'{save_prefix}_scatter.png', dpi=300, bbox_inches='tight')
    print(f'    Saved: {save_prefix}_scatter.png')
    
    plt.show()


def _integrate_trajectories(predictions, ground_truth, heading, dt):
    """Helper function to integrate velocities to trajectories"""
    num_pts = len(predictions)
    cos_t = np.cos(heading)
    sin_t = np.sin(heading)
    
    # Predicted trajectory
    path_pred = np.cumsum(np.column_stack([
        predictions[:, 0] * cos_t - predictions[:, 1] * sin_t,
        predictions[:, 0] * sin_t + predictions[:, 1] * cos_t
    ]) * dt, axis=0)
    
    # Ground truth trajectory
    path_gt = np.cumsum(np.column_stack([
        ground_truth[:, 0] * cos_t - ground_truth[:, 1] * sin_t,
        ground_truth[:, 0] * sin_t + ground_truth[:, 1] * cos_t
    ]) * dt, axis=0)
    
    return path_pred, path_gt