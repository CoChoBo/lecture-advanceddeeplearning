from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .preprocessing import read_frame


class BeatSequenceDataset(Dataset):
    def __init__(self, cache):
        cache=Path(cache)
        self.waves=np.load(cache/'waves.npy',mmap_mode='r')
        self.rr=np.load(cache/'rr.npy',mmap_mode='r')
        self.labels=np.load(cache/'labels.npy',mmap_mode='r')
        self.windows=np.load(cache/'windows.npy',mmap_mode='r')
        self.meta=read_frame(cache/'input_manifest.csv')

    def __len__(self):
        return len(self.windows)

    def __getitem__(self,index):
        indices=np.array(self.windows[index],copy=True)
        valid=indices>=0
        waves=np.zeros((15,280),dtype='float32')
        rr=np.zeros((15,1),dtype='float32')
        labels=np.full(15,-100,dtype='int64')
        waves[valid]=self.waves[indices[valid]]
        rr[valid]=self.rr[indices[valid]]
        labels[valid]=self.labels[indices[valid]]
        return dict(waves=torch.from_numpy(waves),rr=torch.from_numpy(rr),labels=torch.from_numpy(labels),
                    valid=torch.from_numpy(valid),indices=torch.from_numpy(indices))


def loader(dataset,batch_size=16,shuffle=False,generator=None):
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,num_workers=0,
                      pin_memory=False,drop_last=False,generator=generator)
