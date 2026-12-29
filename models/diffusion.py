from math import sqrt
import torch
import torch.nn as nn
import torch.nn.functional as F
class Diffusion():
    #初始化α、β等数组
    def __init__(self,T=1000,beta_start=1e-4,beta_end=0.02):
        #betas
        self.betas = torch.linspace(beta_start,beta_end,T)

        #alphas
        self.alphas = 1-self.betas

        # -αt
        self.alpha_mul = torch.cumprod(self.alphas,dim=0)

        # 加根号的版本
        self.sqrt_alpha_mul = torch.sqrt(self.alpha_mul) #(1000,)
        self.sqrt_alpha_mul_minors_by_one = torch.sqrt(1-self.alpha_mul) #(1000,)
        self.T = T

    #计算真正的前向传播得到的xt (训练用的)
    def q_sample(self, x_start, t,noise=None):
        """
            x_start:传入的x0, (B,C,H,W)
            t:传入的t, 每个batch内的B张图应该各自随机t, (B)
            noise:传入的噪声
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alpha_mul = self.sqrt_alpha_mul.to(x_start.device)
        sqrt_alpha_mul_minors_by_one = self.sqrt_alpha_mul_minors_by_one.to(x_start.device)
        sqrt_alpha_mul_t = self.broad_shape(sqrt_alpha_mul[t].to(x_start.device) , x_start)
        sqrt_alpha_mul_minors_by_one_t = self.broad_shape(sqrt_alpha_mul_minors_by_one[t].to(x_start.device),x_start)
        xt = sqrt_alpha_mul_t * x_start + sqrt_alpha_mul_minors_by_one_t * noise

        return xt , t , noise

    # 把array扩展成x_start的形状
    def broad_shape(self,array,x_start):
        """
        array:形状大概为(B,)
        x_start:(B,C,H,W)
        """
        while len(array.shape)<len(x_start.shape):
            array = array.unsqueeze(-1)
        return array
    
    def random_select_timestep(self, batch_size, device):
        t = torch.randint(0, self.T, (batch_size,),device = device)
        return t
    
    #当生成的时候，先调用UNet预测噪声，然后得到epsilon，再把epsilon和x_t一起输入到Diffusion里反向传播得到最终的x0，也就是高质量图像。

    # 输入x_t, epsilon，得到x_(t-1)
    def p_sample(self,x_t,epsilon,t):
        """
        x_t是噪声图
        epsilon是UNet预测的噪声
        t是步数
        """
        sqrt_alpha = self.broad_shape(torch.sqrt(self.alphas.to(t.device)[t]),x_t) # (B,) -> (B, 1, 1, 1)
        sqrt_mul_alpha = self.broad_shape(self.sqrt_alpha_mul_minors_by_one.to(t.device)[t],x_t) # (B,) -> (B, 1, 1, 1)
        beta = self.broad_shape(self.betas.to(t.device)[t],x_t) # (B,) -> (B, 1, 1, 1)
        alpha_mul_t_1 = self.broad_shape(self.alpha_mul.to(t.device)[t-1],x_t) # (B,) -> (B, 1, 1, 1)
        alpha_mul_t = self.broad_shape(self.alpha_mul.to(t.device)[t],x_t) # (B,) -> (B, 1, 1, 1)


        miu = (1/sqrt_alpha)*x_t - beta / (sqrt_alpha * sqrt_mul_alpha)*epsilon

        sigma = beta * (1-alpha_mul_t_1)/(1-alpha_mul_t)

        z = torch.randn_like(x_t)
        xt_1 = miu + torch.sqrt(sigma)*z
        return xt_1


    def overall_produce(self,x_t,UNet_model):
        UNet_model.eval()
        with torch.no_grad():
            for step in reversed(range(1,self.T)):
                t = torch.full((x_t.shape[0],),step,device = x_t.device)
                epsilon = UNet_model(x_t,t)
                x_t = self.p_sample(x_t,epsilon,t)
            t = torch.full((x_t.shape[0],),0,device = x_t.device)
            epsilon = UNet_model(x_t,t)

            miu = (1/torch.sqrt(self.alphas[0].to(x_t.device)))*x_t - self.betas[0].to(x_t.device)/(torch.sqrt(self.alphas[0]).to(x_t.device)*self.sqrt_alpha_mul_minors_by_one[0].to(x_t.device))*epsilon

            xt_1 = miu
        return xt_1

class DDIM(Diffusion):

    #从x_t -> x_s
    def p_sample(self,x_t,epsilon,t,s,eta = 0.1):
        sqrt_alpha_mul_minors_by_one = self.broad_shape(self.sqrt_alpha_mul_minors_by_one.to(x_t.device)[t] , x_t)
        sqrt_alpha_mul = self.broad_shape(self.sqrt_alpha_mul.to(x_t.device)[t] , x_t)
        alpha_mul_s = self.broad_shape(self.alpha_mul.to(x_t.device)[s], x_t)
        alpha_mul_t = self.broad_shape(self.alpha_mul.to(x_t.device)[t], x_t)
        x0 = (x_t - sqrt_alpha_mul_minors_by_one * epsilon.to(x_t.device)) / sqrt_alpha_mul
        sigma_square = (1 - alpha_mul_t / alpha_mul_s) * (1-alpha_mul_s)/(1-alpha_mul_t) * eta**2
        noise = torch.randn_like(epsilon)
        x_s = torch.sqrt(alpha_mul_s) * x0 + torch.sqrt(sigma_square) * noise + torch.sqrt(1 - alpha_mul_s - sigma_square) * epsilon
        return x_s
    
    def overall_produce(self, x_t, UNet_model,step, eta):
        if step > self.T:
            print('you skip too much steps, so the output may be bad')
        if step <= 0:
            print('error! step can not be smaller than 0')
        UNet_model.eval()
        with torch.no_grad():
            last_step = self.T - 1
            for s in range(self.T - 1, step, -step):
                t = torch.full((x_t.shape[0],), s, dtype=torch.long, device=x_t.device)
                epsilon = UNet_model(x_t, t)
                x_t = self.p_sample(x_t, epsilon, t, t-step,eta)
                last_step = s - step
            
            #最后一步
            last_step_arr = torch.full((x_t.shape[0],),last_step,dtype = torch.long, device = x_t.device)
            epsilon = UNet_model(x_t,last_step_arr)
            x0 = (x_t - self.sqrt_alpha_mul_minors_by_one.to(x_t.device)[last_step] * epsilon.to(x_t.device)) / self.sqrt_alpha_mul.to(x_t.device)[last_step]
        return x0

            



    


