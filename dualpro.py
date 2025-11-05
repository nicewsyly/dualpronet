import torch
import time
import os
import csv
import numpy as np
import math
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import pandas as pd
from torchsummary import summary

window_len=800
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: ",device)
class ProNet(torch.nn.Module):
    def __init__(self):
        super(ProNet,self).__init__()
        conv_layers=[]
        conv_layers.append(nn.Conv1d(1,5,21,padding=10))
        conv_layers.append(nn.LeakyReLU(0.1))
        conv_layers.append(nn.BatchNorm1d(5))
        conv_layers.append(nn.Conv1d(5,3,11,padding=5))
        conv_layers.append(nn.LeakyReLU(0.1))
        conv_layers.append(nn.BatchNorm1d(3))
        conv_layers.append(nn.Conv1d(3,3,5,padding=2))
        conv_layers.append(nn.LeakyReLU(0.1))
        conv_layers.append(nn.BatchNorm1d(3))
        self.conv=nn.Sequential(*conv_layers)
        #self.gapool=nn.AdaptiveAvgPool1d(output_size=1)
        self.gapool = nn.Flatten()
        self.linear=nn.Sequential(
                nn.Linear(3*window_len,100),
                nn.LeakyReLU(0.1),
                nn.Linear(100,80),
                nn.LeakyReLU(0.1),
                nn.Linear(80,50),
                nn.LeakyReLU(0.1),
                nn.Linear(50,20),
                nn.LeakyReLU(0.1),
                nn.Linear(20,1)
                )

    def forward(self,x):
        cov_out=self.conv(x)
        pooled=self.gapool(cov_out)
        sigma=self.linear(pooled).squeeze(-1)
        return sigma

class DualProNet(nn.Module):
    def __init__(self,window_len=800):
        super(DualProNet,self).__init__()
        self.accel_nets=nn.ModuleList([ProNet() for _ in range(3) ])
        self.gyro_nets=nn.ModuleList([ProNet() for _ in range(3) ])
        self.window_len=window_len
    def forward(self,accel_window,gyro_window):
        sig_acc=[]
        sig_gyr=[]
        for i in range(3):
            a=accel_window[:,i:i+1,:]
            g=gyro_window[:,i:i+1,:]
            sig_acc.append(self.accel_nets[i](a))
            sig_gyr.append(self.gyro_nets[i](g))
        sig_acc=torch.stack(sig_acc,dim=1)
        sig_gyr=torch.stack(sig_gyr,dim=1)
        return sig_acc,sig_gyr


       
        
class IMUDataset(Dataset):
    def load_csv(self,csv_file):
        with open(csv_file,'r') as f:
            for i,line in enumerate(f):
                if i == 0:
                    continue
                self.all_data.append([word for word in line.split(',')])

    def load_data(self,csvs):
        print(len(csvs))
        self.all_data=[]
        for csv in csvs:
            print(f"name : {csv}")
            self.load_csv(csv)
        return np.array(self.all_data)

    def __init__(self,csv_files,noise_profile='varying'):
        print(csv_files)
        self.multipliers=noise_profile
        self.data=self.load_data(csv_files)
        print("before splice len is %d" %(len(self.data)))
        rem=len(self.data)%window_len
        self.data=self.data[:-rem]
        self.length=len(self.data)/window_len
        print("after splice len is %d" %(len(self.data)))
        self.gyro_data=self.data[:,1:4]
        self.accel_data=self.data[:,4:]
        self.rng=np.random.RandomState(0)
        print("final before gyro length is %d" %(len(self.gyro_data))) 
        self.gyro=np.split(self.gyro_data,self.length,axis=0)
        self.accel=np.split(self.accel_data,self.length,axis=0)
        print("final gyro length is %d " %(len(self.gyro)))
    def __len__(self):
        return len(self.accel)
     
    def sample_sigma(self):
        base_acc=self.rng.uniform(3e-5,7e-5,size=3).astype(np.float32)
        base_gyr=self.rng.uniform(2e-4,6e-4,size=3).astype(np.float32)
        if self.multipliers=='varying':
            multipliers = 1.0 + 0.5*np.sin(np.linspace(0,2*np.pi,window_len))[None,:]
        else:
            multipliers = np.ones((1,window_len))
        return base_acc, base_gyr, multipliers.astype(np.float32)
    def __getitem__(self,idx):
        accel=self.accel[idx].transpose().astype(np.float32)
        gyro=self.gyro[idx].transpose().astype(np.float32)
        accel_sigma,gyro_sigma,multi=self.sample_sigma()
        noise_accel=np.stack([self.rng.normal(0,accel_sigma[a]*multi.flatten(),size=window_len) for a in range(3)]).astype(np.float32)
        noise_gyro=np.stack([self.rng.normal(0,gyro_sigma[a]*multi.flatten(),size=window_len) for a in range(3)]).astype(np.float32)
        accel_noisy=accel+noise_accel
        gyro_noisy=gyro+noise_gyro
        target_accel=np.sqrt(np.mean((noise_accel)**2,axis=1)).astype(np.float32)
        target_gyro=np.sqrt(np.mean((noise_gyro)**2,axis=1)).astype(np.float32)
        return torch.from_numpy(accel_noisy),torch.from_numpy(gyro_noisy),torch.from_numpy(target_accel),torch.from_numpy(target_gyro)
def collate_fn(batch):
    accels,gyros,target_accel,target_gyro=zip(*batch)
    return torch.stack(accels),torch.stack(gyros),torch.stack(target_accel),torch.stack(target_gyro)

def train_model(model,train_loader,val_loader=None,epochs=20,lr=1e-3,outpath="dualpronet_best.pth"):
    model=model.to(device)
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    criterion=nn.MSELoss()
    best_val=1e12
    for ep in range(1,epochs+1):
        model.train()
        t0=time.time()
        tr_loss=0.0
        for accs,gyrs,tacc,tgyr in train_loader:
            accs=accs.to(device).float()
            gyrs=gyrs.to(device).float()
            tacc=tacc.to(device).float()
            tgyr=tgyr.to(device).float()
            accs_n=accs-accs.mean(dim=2,keepdim=True)
            gyrs_n=gyrs-gyrs.mean(dim=2,keepdim=True)
            pa,pg=model(accs_n,gyrs_n)
            loss=criterion(pa,tacc)+criterion(pg,tgyr)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tr_loss+=loss.item()

        tr_loss/=len(train_loader)
        dt=time.time()-t0
        print(f"[Epoch {ep}] train_loss={tr_loss:.6f} time={dt:.1f}s")
        if val_loader:
            model.eval()
            vl=0.0
            with torch.no_grad():
                for accs,gyrs,tacc,tgyr in val_loader:
                    accs=accs.to(device).float()
                    gyrs=gyrs.to(device).float()
                    tacc=tacc.to(device).float()
                    tgyr=tgyr.to(device).float()
                    accs_n=accs-accs.mean(dim=2,keepdim=True)
                    gyrs_n=gyrs-gyrs.mean(dim=2,keepdim=True)
                    pa,pg=model(accs_n,gyrs_n)
                    vl+=(criterion(pa,tacc)+criterion(pg,tgyr)).item()
                vl/=len(val_loader)
            print(f" val_loss={vl:.6f}")
            if vl<best_val:
                best_val=vl
                torch.save(model.state_dict(),outpath)
                print(" saved best: ",outpath)
    return model


def demo_run(train_files,val_files):
    w=800
    train_ds=IMUDataset(train_files,noise_profile='novarying')
    val_ds=IMUDataset(val_files,noise_profile='novarying')
    train_loader=DataLoader(train_ds,batch_size=32,shuffle=True,collate_fn=collate_fn)
    val_loader=DataLoader(val_ds,batch_size=64,shuffle=True,collate_fn=collate_fn)
    model=DualProNet()
    test=ProNet()
    summary(test.to(device),(1,window_len)) 
    model=train_model(model,train_loader,val_loader,epochs=50,lr=5e-4,outpath="dualpronet_best.pth")
    model.load_state_dict(torch.load("dualpronet_best.pth",map_location=device))
    model.eval()

    ex_acc=torch.randn(1,3,window_len).to(device)
    ex_gyro=torch.randn(1,3,window_len).to(device)
    traced=torch.jit.trace(model,(ex_acc,ex_gyro))
    traced.save("dualpronet_ts.pt")
    return model

def demo_save():
    model=DualProNet()
    for name in model.state_dict():
        print(name)
    device="cpu"
    model.load_state_dict(torch.load("dualpronet_best.pth",map_location=device))
    model.to(device)
    model.eval()
    ex_acc=torch.randn(1,3,window_len).to(device)
    ex_gyro=torch.randn(1,3,window_len).to(device)
    pa,pg=model(ex_acc,ex_gyro)
    print(pa)
    print(pg)
    traced=torch.jit.trace(model,(ex_acc,ex_gyro))
    traced.save("dualpronet_ts.pt")
    return model

if __name__=="__main__":
    #root_path="./euroc_imu_data"
    #train_file=["./MH01_imu.csv","./MH03_imu.csv","./MH05_imu.csv","./V1_02_imu.csv","./V2_01_imu.csv","./V2_03_imu.csv"]
    #val_file=["./MH02_imu.csv","./MH04_imu.csv","./V1_01_imu.csv","./V1_03_imu.csv","./V2_02_imu.csv"]
    root_path="./rk_imu_data"
    train_file=["./case1_1_imu.csv","./case1_2_imu.csv","./case2_1_imu.csv","./case2_2_imu.csv","./case3_1_imu.csv","./case3_2_imu.csv","./case4_1_imu.csv","./case4_2_imu.csv","./case5_1_imu.csv","./case5_2_imu.csv","./case6_2_imu.csv","./case7_1_imu.csv","./case7_2_imu.csv","./case8_1_imu.csv","./case8_2_imu.csv","./case9_1_imu.csv","./case9_2_imu.csv","./case10_2_imu.csv","./case11_1_imu.csv","./case11_2_imu.csv"]
    val_file=["./case1_3_imu.csv","./case2_3_imu.csv","./case3_3_imu.csv","./case4_3_imu.csv","./case5_3_imu.csv","./case6_3_imu.csv","./case7_3_imu.csv","./case8_3_imu.csv","./case9_3_imu.csv","./case10_3_imu.csv","./case11_3_imu.csv"]
    train_files=[os.path.join(root_path,file) for file in train_file]
    val_files=[os.path.join(root_path,file) for file in val_file]
    demo_run(train_files,val_files)
    demo_save()
