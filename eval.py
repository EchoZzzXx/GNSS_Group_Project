import numpy as np
import torch
import warnings

from src import (
    load_imu_data,
    load_ground_truth,
    align_time_series,
    build_sliding_windows,
    VelocityTransformer
)

from src.evaluate import (
    compute_velocity_errors,
    compute_trajectory_errors,
    compute_raw_imu_baseline,
    print_evaluation_report,
    plot_comprehensive_evaluation
)

warnings.filterwarnings('ignore')


# ============== Configuration ==============
GT_PATH = '/home/zx/codes/GNSS/data/MeUrban/UrbanNav_TST_GT_raw.txt'
IMU_PATH = '/home/zx/codes/GNSS/data/MeUrban/xsense_imu_medium_urban1.csv'
MODEL_PATH = 'velocity_transformer_model.pth'

WINDOW_SIZE = 400
STRIDE = 10
VAL_RATIO = 0.2

SAVE_PREFIX = 'eval'  # Prefix for output files


def main():
    print('='*80)
    print('Transformer IMU Velocity Estimation - Evaluation System')
    print('='*80)
    
    # ============== Step 1: Load Data ==============
    print('\n>>> Step 1: Loading data...')
    gt_data = load_ground_truth(GT_PATH)
    imu_data = load_imu_data(IMU_PATH)
    
    # ============== Step 2: Align Time Series ==============
    print('\n>>> Step 2: Aligning time series...')
    aligned_data = align_time_series(imu_data, gt_data)
    
    # ============== Step 3: Build Sliding Windows ==============
    print('\n>>> Step 3: Building sliding windows...')
    window_data = build_sliding_windows(
        aligned_data, 
        window_size=WINDOW_SIZE, 
        stride=STRIDE, 
        val_ratio=VAL_RATIO
    )
    
    # ============== Step 4: Load Model ==============
    print(f'\n>>> Step 4: Loading model from {MODEL_PATH}...')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'    Device: {device}')
    
    model = VelocityTransformer(
        input_dim=6,
        d_model=128,
        nhead=4,
        num_layers=3,
        dim_feedforward=256,
        dropout=0.1,
        max_seq_len=WINDOW_SIZE + 100
    ).to(device)
    
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print('    Model loaded successfully')
    
    # ============== Step 5: Full Prediction ==============
    print('\n>>> Step 5: Running full prediction...')
    X_full = window_data['X_full']
    Y_pred_full = []
    
    with torch.no_grad():
        for i in range(0, len(X_full), 512):
            batch = torch.FloatTensor(X_full[i:i+512]).to(device)
            pred = model(batch).cpu().numpy()
            Y_pred_full.append(pred)
    
    Y_pred_full = np.vstack(Y_pred_full)
    print(f'    Predicted {len(Y_pred_full)} samples')
    
    # ============== Step 6: Compute Velocity Errors ==============
    print('\n>>> Step 6: Computing velocity errors...')
    Y_gt = window_data['Y_full']
    vel_errors = compute_velocity_errors(Y_pred_full, Y_gt)
    print('    Velocity error metrics computed')
    
    # ============== Step 7: Integrate Trajectories ==============
    print('\n>>> Step 7: Integrating trajectories...')
    dt = np.mean(np.diff(aligned_data['time'])) * STRIDE
    
    # Get heading for each prediction point
    num_pts = len(Y_pred_full)
    time_indices = WINDOW_SIZE + np.arange(num_pts) * STRIDE
    time_indices = time_indices.astype(int)
    time_indices = np.clip(time_indices, 0, len(aligned_data['heading']) - 1)
    heading_full = aligned_data['heading'][time_indices]
    
    # Integrate
    cos_t = np.cos(heading_full)
    sin_t = np.sin(heading_full)
    
    path_pred = np.cumsum(np.column_stack([
        Y_pred_full[:, 0] * cos_t - Y_pred_full[:, 1] * sin_t,
        Y_pred_full[:, 0] * sin_t + Y_pred_full[:, 1] * cos_t
    ]) * dt, axis=0)
    
    path_gt = np.cumsum(np.column_stack([
        Y_gt[:, 0] * cos_t - Y_gt[:, 1] * sin_t,
        Y_gt[:, 0] * sin_t + Y_gt[:, 1] * cos_t
    ]) * dt, axis=0)
    
    traj_errors = compute_trajectory_errors(path_pred, path_gt)
    print('    Trajectory error metrics computed')
    
    # ============== Step 8: Print Report ==============
    print_evaluation_report(vel_errors, traj_errors, window_data['split_idx'])
    
    # ============== Step 9: Generate Plots ==============
    print('\n>>> Step 9: Generating evaluation plots...')
    plot_comprehensive_evaluation(
        window_data=window_data,
        predictions=Y_pred_full,
        vel_errors=vel_errors,
        traj_errors=traj_errors,
        heading=heading_full,
        dt=dt,
        save_prefix=SAVE_PREFIX
    )
    
    # ============== Step 10: Additional Analysis ==============
    print('\n>>> Step 10: Computing raw IMU baseline...')
    vel_raw = compute_raw_imu_baseline(
        aligned_data['acc_raw'],
        np.mean(np.diff(aligned_data['time'])),
        WINDOW_SIZE,
        STRIDE,
        len(Y_pred_full)
    )
    
    print(f'    Raw IMU integration computed: {len(vel_raw)} samples')
    print(f'    Raw velocity drift (forward): {vel_raw[-1, 0]:.2f} m/s')
    print(f'    Raw velocity drift (lateral): {vel_raw[-1, 1]:.2f} m/s')
    print(f'    Transformer correction (forward): {vel_raw[-1, 0] - Y_pred_full[-1, 0]:.2f} m/s')
    print(f'    Transformer correction (lateral): {vel_raw[-1, 1] - Y_pred_full[-1, 1]:.2f} m/s')
    
    # ============== Summary ==============
    print('\n' + '='*80)
    print('EVALUATION SUMMARY')
    print('='*80)
    print(f"Model Performance:")
    print(f"  - Velocity MAE (Forward):  {vel_errors['mae_fwd']:.4f} m/s")
    print(f"  - Velocity MAE (Lateral):  {vel_errors['mae_lft']:.4f} m/s")
    print(f"  - R² Score (Forward):      {vel_errors['r2_fwd']:.4f}")
    print(f"  - R² Score (Lateral):      {vel_errors['r2_lft']:.4f}")
    print(f"  - Mean Position Error:     {traj_errors['err_pos'].mean():.2f} m")
    print(f"  - Final Position Error:    {traj_errors['final_drift']:.2f} m")
    print(f"  - Loop Closure Error:      {traj_errors['loop_error']:.2f} m")
    print(f"  - Drift Rate:              {traj_errors['drift_rate']*100:.3f}%")
    
    print('\nOutput Files:')
    print(f"  - {SAVE_PREFIX}_main.png         (6-panel evaluation)")
    print(f"  - {SAVE_PREFIX}_velocity.png     (Velocity details)")
    print(f"  - {SAVE_PREFIX}_scatter.png      (Accuracy scatter plot)")
    print('='*80 + '\n')
    
    print('✅ Evaluation completed successfully!')


if __name__ == '__main__':
    main()