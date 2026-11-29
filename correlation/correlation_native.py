#!/usr/bin/env python

import torch


##########################################################


@torch.compile(dynamic=True)
def _correlation_forward(tenOne, tenTwo, intRadius, intStride):
    intPad = intRadius * intStride
    intWin = (2 * intPad) + 1

    tenUnf = torch.nn.functional.pad(tenTwo, [intPad, intPad, intPad, intPad]).unfold(2, intWin, 1).unfold(3, intWin, 1)

    if intStride > 1:
        tenUnf = tenUnf[:, :, :, :, ::intStride, ::intStride]
    # end

    return (tenOne[:, :, :, :, None, None] * tenUnf).mean(1).permute(0, 3, 4, 1, 2).flatten(1, 2).contiguous()
# end


@torch.compile(dynamic=True)
def _correlation_onegrad(tenTwo, tenOutgrad, intRadius, intStride):
    intSize = (2 * intRadius) + 1
    intPad = intRadius * intStride
    intWin = (2 * intPad) + 1

    tenUnf = torch.nn.functional.pad(tenTwo, [intPad, intPad, intPad, intPad]).unfold(2, intWin, 1).unfold(3, intWin, 1)

    if intStride > 1:
        tenUnf = tenUnf[:, :, :, :, ::intStride, ::intStride]
    # end

    tenGrad = tenOutgrad.view(tenTwo.shape[0], 1, intSize, intSize, tenTwo.shape[2], tenTwo.shape[3]).permute(0, 1, 4, 5, 2, 3)

    return (tenGrad * tenUnf).sum(dim=(4, 5)) / float(tenTwo.shape[1])
# end


@torch.compile(dynamic=True)
def _correlation_twograd(tenOne, tenOutgrad, intRadius, intStride):
    intSize = (2 * intRadius) + 1
    intPad = intRadius * intStride
    intWin = (2 * intPad) + 1

    tenUnf = torch.nn.functional.pad(tenOne, [intPad, intPad, intPad, intPad]).unfold(2, intWin, 1).unfold(3, intWin, 1)
    tenGrad = torch.nn.functional.pad(tenOutgrad.view(tenOne.shape[0], intSize, intSize, tenOne.shape[2], tenOne.shape[3]).flip(1, 2), [intPad, intPad, intPad, intPad]).unfold(3, intWin, 1)

    if intStride > 1:
        tenUnf = tenUnf[:, :, :, :, ::intStride, ::intStride]
        tenGrad = tenGrad[:, :, :, :, :, ::intStride]
    # end

    tenGrad = tenGrad.diagonal(dim1=1, dim2=5).unfold(3, intWin, 1)

    if intStride > 1:
        tenGrad = tenGrad[:, :, :, :, :, ::intStride]
    # end

    tenGrad = tenGrad.diagonal(dim1=1, dim2=5)

    return (tenGrad.unsqueeze(1) * tenUnf).sum(dim=(4, 5)) / float(tenOne.shape[1])
# end


##########################################################


class _FunctionCorrelation(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda', cast_inputs=torch.float32)
    def forward(self, tenOne, tenTwo, intRadius:int, intStride:int):
        assert(tenOne.shape == tenTwo.shape)
        assert(intRadius >= 0 and intStride >= 1)

        tenOne = tenOne.detach().contiguous().float() # manual cast in case amp is not enabled
        tenTwo = tenTwo.detach().contiguous().float() # manual cast in case amp is not enabled

        tenOut = _correlation_forward(tenOne, tenTwo, intRadius, intStride)

        self.save_for_backward(tenOne, tenTwo)
        self.intRadius = intRadius
        self.intStride = intStride

        return tenOut
    # end

    @staticmethod
    @torch.autograd.function.once_differentiable
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(self, tenOutgrad):
        tenOne, tenTwo = self.saved_tensors

        tenOutgrad = tenOutgrad.detach().contiguous().float()

        tenOnegrad = None
        tenTwograd = None

        if self.needs_input_grad[0] == True:
            tenOnegrad = _correlation_onegrad(tenTwo, tenOutgrad, self.intRadius, self.intStride)
        # end

        if self.needs_input_grad[1] == True:
            tenTwograd = _correlation_twograd(tenOne, tenOutgrad, self.intRadius, self.intStride)
        # end

        return tenOnegrad, tenTwograd, None, None
    # end
# end


def FunctionCorrelation(tenOne:torch.Tensor, tenTwo:torch.Tensor, intRadius:int=4, intStride:int=1):
    return _FunctionCorrelation.apply(tenOne, tenTwo, intRadius, intStride)
# end


class ModuleCorrelation(torch.nn.Module):
    def __init__(self, intRadius:int=4, intStride:int=1):
        super().__init__()

        self.intRadius = intRadius
        self.intStride = intStride
    # end

    def forward(self, tenOne:torch.Tensor, tenTwo:torch.Tensor):
        return _FunctionCorrelation.apply(tenOne, tenTwo, self.intRadius, self.intStride)
    # end
# end
