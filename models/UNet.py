import torch
import torch.nn as nn
import torch.nn.functional as F

class UpSample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.Conv = nn.Conv2d(channels,channels//2,3,1,1)
    def forward(self,x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.Conv(x)


class DownSample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.Conv = nn.Conv2d(channels,channels*2,3,2,1)
    def forward(self,x):
        return self.Conv(x)

class TimeBlock(nn.Module):
    def forward(self,x,time_emb):
        raise NotImplementedError

class ResBlock(TimeBlock):
    def __init__(self, in_channels,out_channels, time_emb_channels):
        super().__init__()
        if in_channels == out_channels:
            self.Conv_11 = nn.Identity()
        else:
            self.Conv_11 = nn.Conv2d(in_channels,out_channels,1,1,0)
        self.Conv1 = nn.Conv2d(in_channels,out_channels,3,1,1)
        self.norm1 = nn.GroupNorm(
            8,
            in_channels
        )
        self.Conv2 = nn.Conv2d(out_channels,out_channels,3,1,1)
        self.norm2 = nn.GroupNorm(
            8,
            out_channels
        )
        self.time_mlp = nn.Linear(time_emb_channels,out_channels)
        self.act = nn.SiLU()

    def forward(self, x, time_emb):
        time_embedding = self.time_mlp(time_emb)
        time_embedding = time_embedding[:,:,None,None]
        res = self.norm1(x)
        res=self.Conv1(self.act(res))
        res = res + time_embedding
        res = self.norm2(res)
        res = self.Conv2(self.act(res))
        return res + self.Conv_11(x)

def t_to_emb(t, channels):
    """
    t:0-T随机选的整数(B,) t_emb = [cos(w1x),cos(w2x),...cos(w_channels/2x),sin(w1x),sin(w2x),...sin(w_channel/2x)] (B,channels)
    channels:把t映射到channels长度的tensor(int)
    """
    half=channels//2
    w=torch.exp(-torch.log(torch.tensor(10000))*torch.arange(half)/half).to(t.device) #(half,)
    t=t[:,None]
    w=w[None,:]
    coss = torch.cos(t * w)
    sins = torch.sin(t * w)
    t_emb = torch.cat([coss,sins],dim=-1)

    return t_emb

class TimeBlocksSequential(nn.Sequential):
    def forward(self,x,time_emb):
        for l in self:
            if isinstance(l , TimeBlock):
                x = l(x,time_emb)
            else:
                x = l(x)
        return x

class EncoderBlock(nn.Module):
    def __init__(self,in_channels,out_channels,time_emb_channels):
        super().__init__()
        self.block1 = ResBlock(in_channels,out_channels,time_emb_channels)
        self.block2 = ResBlock(out_channels,out_channels,time_emb_channels)
        self.downblock = DownSample(out_channels)
    def forward(self,x,time_embedding):
        res = self.block1(x,time_embedding)
        res = self.block2(res,time_embedding)
        skip = res
        res = self.downblock(res)
        return res,skip

class DecoderBlock(nn.Module):
    def __init__(self,channels,skip_channels,time_emb_channels):
        super().__init__()
        self.upblock = UpSample(channels)
        up_out_channels = channels//2
        channels = up_out_channels + skip_channels
        self.block1 = ResBlock(channels,up_out_channels,time_emb_channels)
        self.block2 = ResBlock(up_out_channels,up_out_channels,time_emb_channels)
    def forward(self,x,skip,time_embedding):
        # x是没有经过skip-connection的
        res = self.upblock(x)
        res = self.block1(torch.cat([res,skip],dim=1),time_embedding)
        res = self.block2(res,time_embedding)
        return res


class UNet(nn.Module):
    def __init__(self, channels,time_emb_channels):
        super().__init__()
        self.channels = channels
        self.Conv1 = nn.Conv2d(3,self.channels,3,1,1)
        self.time_emb_channels = time_emb_channels

        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        save_channels = []
        #encoder:res-res-down-res-res-down-res-res-down
        for i in range(3):
            save_channels.append(self.channels)
            self.encoder.append(EncoderBlock(self.channels,self.channels,self.time_emb_channels))
            self.channels = self.channels*2


        self.middle_layer = TimeBlocksSequential(
            ResBlock(self.channels,self.channels,self.time_emb_channels),
            ResBlock(self.channels,self.channels,self.time_emb_channels)
        )

        #decoder: up-res-res-up-res-res-up-res-res-conv
        for i in range(3):
            self.decoder.append(DecoderBlock(self.channels,save_channels.pop(),self.time_emb_channels))
            self.channels = self.channels//2 

        self.end = nn.Conv2d(self.channels,3,1,1,0)
        nn.init.zeros_(self.end.weight)
        nn.init.zeros_(self.end.bias)
    def forward(self, x_t, t):
        res = self.Conv1(x_t)
        time_emb = t_to_emb(t,self.time_emb_channels)
        skips = []
        for l in self.encoder:
            res,skip = l(res, time_emb)
            skips.append(skip)
        res = self.middle_layer(res,time_emb)
        for l in self.decoder:
            res = l(res,skips.pop(),time_emb)
        res = self.end(res)
        return res
        
if __name__=='__main__':
    model = UNet(64,128)
    x = torch.randn((8,3,256,256))
    t = torch.randint(0,1000,(8,))
    epsilon = model(x,t)
    print(epsilon.shape)


