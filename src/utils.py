import numpy as np
import matplotlib.pyplot as plt


def integrate_trajectory(predictions, ground_truth, heading, dt, split_idx):
    """
    Integrate velocity to trajectory in global frame
    
    Args:
        predictions: Predicted velocities [N, 2]
        ground_truth: Ground truth velocities [N, 2]
        heading: Heading angles in radians [N]
        dt: Time step
        split_idx: Train/test split index
        
    Returns:
        dict: Integrated trajectories and errors
    """
    num_pts = len(predictions)
    
    # Initialize positions
    pos_pred = np.array([0.0, 0.0])
    path_pred = np.zeros((num_pts, 2))
    pos_gt = np.array([0.0, 0.0])
    path_gt = np.zeros((num_pts, 2))
    
    # Integration loop
    for i in range(num_pts):
        theta = heading[i]
        c = np.cos(theta)
        s = np.sin(theta)
        
        # Predicted trajectory (body frame -> global frame)
        v_n_p = predictions[i, 0] * c - predictions[i, 1] * s
        v_e_p = predictions[i, 0] * s + predictions[i, 1] * c
        pos_pred = pos_pred + np.array([v_n_p, v_e_p]) * dt
        path_pred[i, :] = pos_pred
        
        # Ground truth trajectory
        v_n_g = ground_truth[i, 0] * c - ground_truth[i, 1] * s
        v_e_g = ground_truth[i, 0] * s + ground_truth[i, 1] * c
        pos_gt = pos_gt + np.array([v_n_g, v_e_g]) * dt
        path_gt[i, :] = pos_gt
    
    # Compute errors
    position_errors = np.linalg.norm(path_pred - path_gt, axis=1)
    loop_error = np.linalg.norm(path_pred[-1, :] - path_pred[0, :])
    
    return {
        'path_pred': path_pred,
        'path_gt': path_gt,
        'position_errors': position_errors,
        'loop_error': loop_error
    }


def plot_results(window_data, trajectory_data, predictions, 
                 train_losses, val_losses, save_prefix='transformer'):
    """
    Generate comprehensive evaluation plots
    
    Args:
        window_data: Dictionary from build_sliding_windows()
        trajectory_data: Dictionary from integrate_trajectory()
        predictions: Full predictions array
        train_losses: Training loss history
        val_losses: Validation loss history
        save_prefix: Prefix for saved figure filenames
    """
    plt.rcParams['font.size'] = 10
    plt.rcParams['figure.dpi'] = 100
    
    split_idx = window_data['split_idx']
    Y_full = window_data['Y_full']
    path_pred = trajectory_data['path_pred']
    path_gt = trajectory_data['path_gt']
    loop_error = trajectory_data['loop_error']
    
    # Figure 1: Trajectory & Validation
    fig1 = plt.figure(figsize=(14, 6))
    fig1.suptitle('Trajectory & Validation (Transformer Version)', 
                  fontsize=14, fontweight='bold')
    
    # Subplot 1: Velocity validation
    ax1 = fig1.add_subplot(1, 2, 1)
    start_val = split_idx
    len_val = min(1000, len(predictions) - start_val)
    idx_range = np.arange(start_val, start_val + len_val)
    
    ax1.plot(Y_full[idx_range, 0], 'k', linewidth=3, label='Ground Truth')
    ax1.plot(predictions[idx_range, 0], color='orange', linewidth=1.5, 
             label='Transformer Prediction')
    ax1.set_title('Velocity Validation (Test Set)')
    ax1.legend()
    ax1.grid(True)
    ax1.set_ylabel('Velocity (m/s)')
    ax1.set_xlabel('Sample Index')
    
    # Subplot 2: Full trajectory
    ax2 = fig1.add_subplot(1, 2, 2)
    ax2.plot(path_gt[:, 1], path_gt[:, 0], 'k-', linewidth=4, label='Ground Truth')
    ax2.plot(path_pred[:split_idx, 1], path_pred[:split_idx, 0], 'c-', 
             linewidth=1.5, label='Train')
    ax2.plot(path_pred[split_idx:, 1], path_pred[split_idx:, 0], 
             color='orange', linewidth=1.5, label='Test')
    
    # Mark start and end points
    ax2.plot(path_pred[0, 1], path_pred[0, 0], 'go', markersize=12, 
             markerfacecolor='g', label='Start')
    ax2.plot(path_pred[-1, 1], path_pred[-1, 0], 'bs', markersize=12, 
             markerfacecolor='y', label='End')
    
    ax2.set_title('Full Trajectory')
    ax2.legend()
    ax2.set_xlabel('East (m)')
    ax2.set_ylabel('North (m)')
    ax2.axis('equal')
    ax2.grid(True)
    
    ax2.text(path_pred[0, 1], path_pred[0, 0] - 20, 
             f'Loop Error: {loop_error:.2f}m', 
             fontsize=12, fontweight='bold', 
             bbox=dict(facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(f'trajectory_validation_{save_prefix}.png', dpi=150)
    print(f'    Saved: trajectory_validation_{save_prefix}.png')
    
    # Figure 2: Training loss curves
    fig2 = plt.figure(figsize=(10, 4))
    plt.plot(train_losses, 'b-', label='Train Loss', linewidth=2)
    plt.plot(val_losses, 'r-', label='Val Loss', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Training Progress (Transformer)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'training_loss_{save_prefix}.png', dpi=150)
    print(f'    Saved: training_loss_{save_prefix}.png')
    
    plt.show()


def compute_raw_integration(acc_raw, dt, window_size, stride, num_predictions):
    """
    Compute raw IMU integration for comparison
    
    Args:
        acc_raw: Raw acceleration data
        dt: Time step
        window_size: Window size for downsampling
        stride: Stride for downsampling
        num_predictions: Number of predicted samples
        
    Returns:
        Downsampled raw velocity integration
    """
    acc_detrend = acc_raw - np.mean(acc_raw, axis=0)
    vel_raw_full = np.cumsum(acc_detrend, axis=0) * dt
    vel_raw_plot = vel_raw_full[window_size::stride, :]
    len_plot = min(len(vel_raw_plot), num_predictions)
    return vel_raw_plot[:len_plot]