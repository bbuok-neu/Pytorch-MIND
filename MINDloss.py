import torch
from torch import nn
from torch.nn import functional as F
import numpy as np


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


class MINDModule(nn.Module):
    def __init__(self, patch_size, neigh_size, sigma, eps, image_size0, image_size1, neigh4=True):
        super(MINDModule, self).__init__()
        self.patch_size = patch_size
        self.neigh_size = neigh_size
        self.sigma = sigma
        self.eps = eps
        self.image_size0 = image_size0
        self.image_size1 = image_size1
        self.neigh4 = neigh4

    def forward(self, image):
        # compute the Modality independent neighbourhood descriptor (MIND) of input image.
        # input image is 384 x 256 x input_c_dim
        # output MIND is (384-P-R+2) x (256-P-R+2) x R*R
        reduce_size = int((self.patch_size + self.neigh_size - 2) / 2)

        # estimate the local variance of each pixel within the input image.
        Vimg = torch.add(self.Dp(image, -1, 0, self.sigma, self.patch_size), self.Dp(image, 1, 0, self.sigma, self.patch_size))
        Vimg = torch.add(Vimg, self.Dp(image, 0, -1, self.sigma, self.patch_size))
        Vimg = torch.add(Vimg, self.Dp(image, 0, 1, self.sigma, self.patch_size))
        Vimg = torch.div(Vimg, 4) + torch.mul(torch.ones_like(Vimg), self.eps)

        # estimate the (R*R)-length MIND feature by shifting the input image by R*R times.
        xshift_vec = np.arange(-(self.neigh_size // 2), self.neigh_size - (self.neigh_size // 2))
        yshift_vec = np.arange(-(self.neigh_size // 2), self.neigh_size - (self.neigh_size // 2))
        output = None

        if self.neigh4 == False:
            for xshift in xshift_vec:
                for yshift in yshift_vec:
                    if (xshift, yshift) == (0, 0):
                        continue
                    MIND_tmp = torch.exp(torch.mul(torch.div(self.Dp(image, xshift, yshift, self.sigma, self.patch_size), Vimg), -1))
                    tmp = MIND_tmp[:, :, reduce_size:(self.image_size0 - reduce_size), reduce_size:(self.image_size1 - reduce_size)]
                    if output is None:
                        output = tmp
                    else:
                        output = torch.cat([output, tmp], 1)
        else:
            MIND_tmp = torch.exp(torch.mul(torch.div(self.Dp(image, -1, 0, self.sigma, self.patch_size), Vimg), -1))
            output = MIND_tmp[:, :, reduce_size:(self.image_size0 - reduce_size),reduce_size:(self.image_size1 - reduce_size)]
            MIND_tmp = torch.exp(torch.mul(torch.div(self.Dp(image, 1, 0, self.sigma, self.patch_size), Vimg), -1))
            tmp = MIND_tmp[:, :, reduce_size:(self.image_size0 - reduce_size),reduce_size:(self.image_size1 - reduce_size)]
            output = torch.cat([output, tmp], 1)
            MIND_tmp = torch.exp(torch.mul(torch.div(self.Dp(image, 0, -1, self.sigma, self.patch_size), Vimg), -1))
            tmp = MIND_tmp[:, :, reduce_size:(self.image_size0 - reduce_size),reduce_size:(self.image_size1 - reduce_size)]
            output = torch.cat([output, tmp], 1)
            MIND_tmp = torch.exp(torch.mul(torch.div(self.Dp(image, 0, 1, self.sigma, self.patch_size), Vimg), -1))
            tmp = MIND_tmp[:, :, reduce_size:(self.image_size0 - reduce_size),reduce_size:(self.image_size1 - reduce_size)]
            output = torch.cat([output, tmp], 1)


        # normalization.
        input_max, _ = torch.max(output, dim=1, keepdim=True)  # 在第2维上计算最大值，并保持维度
        output = torch.div(output, input_max)

        return output

    def Dp(self, image, xshift, yshift, sigma, patch_size):
        shift_image = self.torch_image_translate(image, xshift, yshift, interpolation='nearest')
        diff = torch.sub(image, shift_image)
        diff_square = torch.mul(diff, diff)
        res = torch.conv2d(diff_square, weight=torch.from_numpy(self.gaussian_kernel(sigma, patch_size)).to(device), stride=1, padding=3)
        return res

    @staticmethod
    def gaussian_kernel(sigma, sz):
        xpos_vec = np.arange(sz)
        ypos_vec = np.arange(sz)
        output = np.ones([1, 1, sz, sz], dtype=np.single)
        midpos = sz // 2
        for xpos in xpos_vec:
            for ypos in ypos_vec:
                output[:, :, xpos, ypos] = np.exp(-((xpos - midpos) ** 2 + (ypos - midpos) ** 2) / (2 * sigma ** 2)) / (
                            2 * np.pi * sigma ** 2)
        return output

    @staticmethod
    def torch_image_translate(input_, tx, ty, interpolation='nearest'):
        # got these parameters from solving the equations for pixel translations
        translation_matrix = torch.zeros([input_.size(0), 3, 3], dtype=torch.float)
        translation_matrix[:, 0, 0] = 1.0
        translation_matrix[:, 1, 1] = 1.0
        translation_matrix[:, 0, 2] = -2 * tx / (input_.size()[2] - 1)
        translation_matrix[:, 1, 2] = -2 * ty / (input_.size()[3] - 1)
        translation_matrix[:, 2, 2] = 1.0
        grid = F.affine_grid(translation_matrix[:, 0:2, :], input_.size()).to(input_.device)
        wrp = F.grid_sample(input_, grid, mode=interpolation)
        return wrp

    def MIND_loss(self, input, target):
        input = input.mean(dim=1).unsqueeze(1)
        target = target.mean(dim=1).unsqueeze(1)
        input_feature = self.forward(input)
        target_feature = self.forward(target)
        l1 = nn.L1Loss()
        return l1(input_feature, target_feature)