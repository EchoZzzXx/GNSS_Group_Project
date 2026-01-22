import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from scipy.interpolate import interp1d


def load_ground_truth(filepath):
    """
    Load ground truth data from file
    
    Args:
        filepath: Path to ground truth file
        
    Returns:
        dict: Dictionary containing time, velocities, and heading
    """
    try:
        raw_gt = pd.read_csv(filepath, delim_whitespace=True, skiprows=2, header=None)
        raw_gt = raw_gt.dropna()
        
        t_gt = raw_gt.iloc[:, 2].values  # GPSTime (column 3, index 2)
        gt_vel_fwd = raw_gt.iloc[:, 11].values  # VelBdyY
        gt_vel_lft = raw_gt.iloc[:, 10].values  # VelBdyX
        gt_heading = raw_gt.iloc[:, 18].values  # Heading
        
        print(f'    Ground Truth loaded: {1/np.mean(np.diff(t_gt)):.2f} Hz, {len(t_gt)} samples')
        
        return {
            'time': t_gt,
            'vel_fwd': gt_vel_fwd,
            'vel_lft': gt_vel_lft,
            'heading': gt_heading
        }
    except Exception as e:
        raise RuntimeError(f'Failed to load ground truth file: {e}')


def load_imu_data(filepath):
    """
    Load IMU data from CSV file
    
    Args:
        filepath: Path to IMU CSV file
        
    Returns:
        dict: Dictionary containing time, accelerations, and gyroscopes
    """
    try:
        imu_tab = pd.read_csv(filepath)
        
        # Time conversion (ns -> s)
        t_imu_raw = imu_tab['%time'].values
        if np.mean(t_imu_raw) > 1e18:
            t_imu_raw = t_imu_raw * 1e-9
        
        # IMU axis mapping: Forward=AccX, Left=AccY, Up=AccZ
        acc_x = imu_tab['field.linear_acceleration.x'].values
        acc_y = imu_tab['field.linear_acceleration.y'].values
        acc_z = imu_tab['field.linear_acceleration.z'].values
        
        gyr_x = imu_tab['field.angular_velocity.x'].values
        gyr_y = imu_tab['field.angular_velocity.y'].values
        gyr_z = imu_tab['field.angular_velocity.z'].values
        
        imu_acc = np.column_stack([acc_x, acc_y, acc_z])
        imu_gyr = np.column_stack([gyr_x, gyr_y, gyr_z])
        
        # Angular velocity unit conversion (Deg -> Rad)
        if np.max(np.abs(imu_gyr)) > 15:
            print('    Angular velocity converted from deg/s to rad/s')
            imu_gyr = imu_gyr / 57.3
        
        print(f'    IMU data loaded: {1/np.mean(np.diff(t_imu_raw)):.2f} Hz, {len(t_imu_raw)} samples')
        
        return {
            'time': t_imu_raw,
            'acc': imu_acc,
            'gyr': imu_gyr
        }
    except Exception as e:
        raise RuntimeError(f'Failed to load IMU file: {e}')


def align_time_series(imu_data, gt_data):
    """
    Align IMU and ground truth time series
    
    Args:
        imu_data: Dictionary from load_imu_data()
        gt_data: Dictionary from load_ground_truth()
        
    Returns:
        dict: Aligned data with normalized features and labels
    """
    # Time alignment
    t_offset = gt_data['time'][0] - imu_data['time'][0]
    t_imu_aligned = imu_data['time'] + t_offset
    
    t_s = max(gt_data['time'][0], t_imu_aligned[0])
    t_e = min(gt_data['time'][-1], t_imu_aligned[-1])
    idx_valid = (t_imu_aligned >= t_s) & (t_imu_aligned <= t_e)
    
    # Extract valid data
    target_time = t_imu_aligned[idx_valid]
    final_acc = imu_data['acc'][idx_valid, :]
    final_gyr = imu_data['gyr'][idx_valid, :]
    
    # Interpolate ground truth to IMU timestamps
    interp_fwd = interp1d(gt_data['time'], gt_data['vel_fwd'], 
                          kind='linear', fill_value='extrapolate')
    interp_lft = interp1d(gt_data['time'], gt_data['vel_lft'], 
                          kind='linear', fill_value='extrapolate')
    label_vel_fwd = interp_fwd(target_time)
    label_vel_lft = interp_lft(target_time)
    
    # Heading interpolation (with unwrap)
    heading_unwrap = np.unwrap(np.deg2rad(gt_data['heading']))
    interp_heading = interp1d(gt_data['time'], heading_unwrap, 
                              kind='linear', fill_value='extrapolate')
    label_heading_rad = interp_heading(target_time)
    
    # Data normalization
    X_Raw = np.hstack([final_acc, final_gyr])
    mean_X = np.mean(X_Raw, axis=0)
    std_X = np.std(X_Raw, axis=0)
    std_X[std_X == 0] = 1
    X_Norm = (X_Raw - mean_X) / std_X
    
    Y_Raw = np.column_stack([label_vel_fwd, label_vel_lft])
    
    print(f'    Time series aligned: {len(target_time)} samples')
    
    return {
        'time': target_time,
        'X_norm': X_Norm,
        'Y_raw': Y_Raw,
        'heading': label_heading_rad,
        'acc_raw': final_acc,
        'mean_X': mean_X,
        'std_X': std_X
    }


def build_sliding_windows(aligned_data, window_size=400, stride=10, val_ratio=0.2):
    """
    Build sliding windows for training
    
    Args:
        aligned_data: Dictionary from align_time_series()
        window_size: Number of timesteps per window
        stride: Sliding stride
        val_ratio: Validation set ratio
        
    Returns:
        dict: Train/validation datasets and metadata
    """
    X_Norm = aligned_data['X_norm']
    Y_Raw = aligned_data['Y_raw']
    
    num_samples = (len(aligned_data['time']) - window_size) // stride
    XTrain = []
    YTrain = []
    
    for k in range(num_samples):
        idx_s = k * stride
        idx_e = idx_s + window_size
        
        XTrain.append(X_Norm[idx_s:idx_e, :].T)  # [6, window_size]
        YTrain.append(Y_Raw[idx_e - 1, :])       # [2]
    
    XTrain = np.array(XTrain)  # [num_samples, 6, window_size]
    YTrain = np.array(YTrain)  # [num_samples, 2]
    
    # Train/validation split
    split_idx = int((1 - val_ratio) * num_samples)
    X_tr = XTrain[:split_idx]
    Y_tr = YTrain[:split_idx]
    X_val = XTrain[split_idx:]
    Y_val = YTrain[split_idx:]
    
    print(f'    Training samples: {len(X_tr)}, Validation samples: {len(X_val)}')
    
    return {
        'X_train': X_tr,
        'Y_train': Y_tr,
        'X_val': X_val,
        'Y_val': Y_val,
        'X_full': XTrain,
        'Y_full': YTrain,
        'split_idx': split_idx,
        'window_size': window_size,
        'stride': stride
    }


class IMUVelocityDataset(Dataset):
    """
    PyTorch Dataset for IMU velocity estimation
    """
    def __init__(self, X, Y):
        """
        Args:
            X: Input features [N, 6, window_size]
            Y: Target velocities [N, 2]
        """
        self.X = torch.FloatTensor(X)
        self.Y = torch.FloatTensor(Y)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]