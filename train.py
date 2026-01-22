import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import warnings

from src import (
    load_imu_data,
    load_ground_truth,
    align_time_series,
    build_sliding_windows,
    IMUVelocityDataset,
    VelocityTransformer,
    integrate_trajectory,
    plot_results
)

warnings.filterwarnings('ignore')



GT_file = '/home/zx/codes/GNSS/data/MeUrban/UrbanNav_TST_GT_raw.txt'
IMU_file = '/home/zx/codes/GNSS/data/MeUrban/xsense_imu_medium_urban1.csv'

window_size = 400   # 400Hz IMU, approximately 1 second
stride = 10
val_ratio = 0.2
epochs = 30
batch_size = 128    
lr = 1e-4

model_save_path = 'velocity_transformer_model.pth'


def main():
    print('='*80)
    print('Transformer-based IMU Velocity Estimation - Training Pipeline')
    print('='*80)
    
    gt_data = load_ground_truth(GT_file)
    imu_data = load_imu_data(IMU_file)
    
    aligned_data = align_time_series(imu_data, gt_data)
    
    window_data = build_sliding_windows(
        aligned_data, 
        window_size=window_size, 
        stride=stride, 
        val_ratio=val_ratio
    )
    
    train_dataset = IMUVelocityDataset(window_data['X_train'], window_data['Y_train'])
    val_dataset = IMUVelocityDataset(window_data['X_val'], window_data['Y_val'])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    print(f'    Train batches: {len(train_loader)}, Val batches: {len(val_loader)}')
    

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'    Device: {device}')
    
    model = VelocityTransformer(
        input_dim=6,
        d_model=128,
        nhead=4,
        num_layers=3,
        dim_feedforward=256,
        dropout=0.1,
        max_seq_len=window_size + 100
    ).to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    print(f'    Model parameters: {sum(p.numel() for p in model.parameters()):,}')
    
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        for X_batch, Y_batch in train_loader:
            X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, Y_batch)
            loss.backward()
            
            # Gradient clipping (important for Transformer stability)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, Y_batch in val_loader:
                X_batch, Y_batch = X_batch.to(device), Y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, Y_batch)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        scheduler.step()
        
        # Print progress
        if (epoch + 1) % 1 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], '
                  f'Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
    
    print('\n>>> Training completed!')
    

    model.eval()
    Y_pred_full = []
    
    X_full = window_data['X_full']
    with torch.no_grad():
        for i in range(0, len(X_full), 512):
            batch = torch.FloatTensor(X_full[i:i+512]).to(device)
            pred = model(batch).cpu().numpy()
            Y_pred_full.append(pred)
    
    Y_pred_full = np.vstack(Y_pred_full)
    print(f'    Predicted samples: {len(Y_pred_full)}')
    
    num_pts = len(Y_pred_full)
    dt = np.mean(np.diff(aligned_data['time'])) * stride
    
    time_indices = window_size + np.arange(num_pts) * stride
    time_indices = time_indices.astype(int)
    time_indices = np.clip(time_indices, 0, len(aligned_data['heading']) - 1)
    heading_full = aligned_data['heading'][time_indices]
    
    trajectory_data = integrate_trajectory(
        predictions=Y_pred_full,
        ground_truth=window_data['Y_full'],
        heading=heading_full,
        dt=dt,
        split_idx=window_data['split_idx']
    )
    
    print(f'    Loop closure error: {trajectory_data["loop_error"]:.2f} m')
    print(f'    Mean position error: {trajectory_data["position_errors"].mean():.2f} m')
    
    plot_results(
        window_data=window_data,
        trajectory_data=trajectory_data,
        predictions=Y_pred_full,
        train_losses=train_losses,
        val_losses=val_losses,
        save_prefix='transformer'
    )
    
    torch.save(model.state_dict(), model_save_path)
    print('    Model saved successfully!')
    
    print('\n' + '='*80)
    print('Training pipeline completed!')
    print('='*80)


if __name__ == '__main__':
    main()