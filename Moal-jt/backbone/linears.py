'''
Reference:
https://github.com/hshustc/CVPR19_Incremental_Learning/blob/master/cifar100-class-incremental/modified_linear.py
'''
import math
import jittor as jt
from jittor import Module
from jittor import nn

#jt.flags.use_cuda = 1
class SimpleLinear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super(SimpleLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(jt.randn(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(jt.randn(out_features))
        else:
            self.bias = None
        self.reset_parameters()

    def reset_parameters(self):
        jt.init.kaiming_uniform_(self.weight, nonlinearity='linear')
        jt.init.constant_(self.bias, 0)

    def execute(self, input):
        return {'logits': nn.linear(input, self.weight, self.bias)}

class SimpleLinear2(Module):
    def __init__(self, in_features, out_features, bias=True):
        super(SimpleLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(jt.randn(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(jt.randn(out_features))
        else:
            self.bias = None
        self.reset_parameters()

    def reset_parameters(self):
        jt.init.kaiming_uniform_(self.weight, nonlinearity='linear')
        jt.init.constant_(self.bias, 0)

    def execute(self, input):
        return {'train_logits': nn.linear(input, self.weight, self.bias)}

class CosineLinear(Module):
    def __init__(self, in_features, out_features, nb_proxy=1, to_reduce=False, sigma=True):
        super(CosineLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features * nb_proxy
        self.nb_proxy = nb_proxy
        self.to_reduce = to_reduce
        self.weight = nn.Parameter(jt.randn(self.out_features, in_features))
        if sigma:
            self.sigma = nn.Parameter(jt.randn(1))
        else:
            self.sigma = None
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        jt.init.uniform_(self.weight, -stdv, stdv)
        if self.sigma is not None:
            jt.init.fill(self.weight, 1)

    def execute(self, input):
        out = nn.linear(jt.normalize(input, p=2, dim=1, eps=1e-12), jt.normalize(self.weight, p=2, dim=1, eps=1e-12))

        if self.to_reduce:
            out = reduce_proxies(out, self.nb_proxy)

        if self.sigma is not None:
            out = self.sigma * out

        return {'logits': out}
    
class CosineLinear2(Module):
    def __init__(self, in_features, out_features, nb_proxy=1, to_reduce=False, sigma=True):
        super(CosineLinear2, self).__init__()
        self.in_features = in_features
        self.out_features = out_features * nb_proxy
        self.nb_proxy = nb_proxy
        self.to_reduce = to_reduce
        self.weight = nn.Parameter(jt.randn(self.out_features, in_features))
        if sigma:
            self.sigma = nn.Parameter(jt.randn(1))
        else:
            self.sigma = None
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        jt.init.uniform_(self.weight, -stdv, stdv)
        if self.sigma is not None:
            jt.init.fill(self.weight, 1)

    def execute(self, input):
        out = nn.linear(jt.normalize(input, p=2, dim=1, eps=1e-12), jt.normalize(self.weight, p=2, dim=1, eps=1e-12))

        if self.to_reduce:
            out = reduce_proxies(out, self.nb_proxy)

        if self.sigma is not None:
            out = self.sigma * out

        return {'train_logits': out}
    
class SplitCosineLinear(Module):
    def __init__(self, in_features, out_features1, out_features2, nb_proxy=1, sigma=True):
        super(SplitCosineLinear, self).__init__()
        self.in_features = in_features
        self.out_features = (out_features1 + out_features2) * nb_proxy
        self.nb_proxy = nb_proxy
        self.fc1 = CosineLinear(in_features, out_features1, nb_proxy, False, False)
        self.fc2 = CosineLinear(in_features, out_features2, nb_proxy, False, False)
        if sigma:
            self.sigma = jt.Parameter(jt.randn(1))
            jt.init.fill(self.sigma, 1)
        else:
            self.sigma = None

    def execute(self, x):
        out1 = self.fc1(x)
        out2 = self.fc2(x)
        
        out = jt.concat([out1['logits'], out2['logits']], dim=1)
        
        out = reduce_proxies(out, self.nb_proxy)
        
        if self.sigma is not None:
            out = self.sigma * out

        return {
            'old_scores': reduce_proxies(out1['logits'], self.nb_proxy),
            'new_scores': reduce_proxies(out2['logits'], self.nb_proxy),
            'logits': out
        }

def reduce_proxies(out, nb_proxy):
    if nb_proxy == 1:
        return out
    bs = out.shape[0]
    nb_classes = out.shape[1] / nb_proxy
    assert nb_classes.is_integer(), 'Shape error'
    nb_classes = int(nb_classes)
    
    simi_per_class = jt.reshape(out, (bs, nb_classes, nb_proxy))
    attentions = nn.softmax(simi_per_class, dim=-1)
    
    return (attentions * simi_per_class).sum(-1)

class AC_Linear(Module):
    def __init__(self, in_features, Hidden, out_dim):
        super(AC_Linear, self).__init__()
        self.in_features = in_features
        self.hidden = Hidden
        self.out_features = out_dim
        bias_fe = False

        self.fc = nn.Sequential(
            nn.Linear(self.in_features, self.hidden, bias=bias_fe),
            nn.ReLU(),
            nn.Linear(self.hidden, self.out_features, bias=False)
        )

    def execute(self, input):
        hidden_feature = nn.Sequential(*self.fc[:2])(input)
        out = self.fc(input)
        return {'hidden_feature': hidden_feature, 'logits': out}