import copy
import logging
import jittor as jt
from jittor import nn, Module
from backbone.linears import SimpleLinear, SplitCosineLinear, CosineLinear, AC_Linear,CosineLinear2,SimpleLinear2
#import jimm

#jt.flags.use_cuda = 1
def get_backbone(args, pretrained=False):
    name = args["backbone_type"].lower()
    if name == "pretrained_vit_b16_224_adapter_dino":
        from backbone import vision_transformer_adapter
        from easydict import EasyDict
        ffn_num = args["ffn_num"]
        tuning_config = EasyDict(
            # AdaptFormer.
            ffn_adapt=True,
            ffn_option="parallel",
            ffn_adapter_layernorm_option="none",
            ffn_adapter_init_option="lora",
            ffn_adapter_scalar="0.1",
            ffn_num=ffn_num,
            d_model=768,
            # VPT related
            vpt_on=False,
            vpt_num=0,
        )
        model = vision_transformer_adapter.vit_base_patch16_224_adapter_dino(num_classes=0,
            global_pool=False, drop_path_rate=0.0, tuning_config=tuning_config)
        model.out_dim = 768
        return model.eval()
    elif name == "pretrained_vit_b16_224_adapter_ibot":
        from backbone import vision_transformer_adapter
        from easydict import EasyDict
        ffn_num = args["ffn_num"]
        tuning_config = EasyDict(
            # AdaptFormer.
            ffn_adapt=True,
            ffn_option="parallel",
            ffn_adapter_layernorm_option="none",
            ffn_adapter_init_option="lora",
            ffn_adapter_scalar="0.1",
            ffn_num=ffn_num,
            d_model=768,
            # VPT related
            vpt_on=False,
            vpt_num=0,
        )
        model = vision_transformer_adapter.vit_base_patch16_224_adapter_ibot(num_classes=0,
            global_pool=False, drop_path_rate=0.0, tuning_config=tuning_config)
        model.out_dim = 768
        return model.eval()

    elif '_adapter' in name:
        ffn_num = args["ffn_num"]
        if args["model_name"] == "adapt_ac_com_sdc_ema_auto" :
            from backbone import vision_transformer_adapter
            from easydict import EasyDict
            tuning_config = EasyDict(
                # AdaptFormer.
                ffn_adapt=True,
                ffn_option="parallel",
                ffn_adapter_layernorm_option="none",
                ffn_adapter_init_option="lora",
                ffn_adapter_scalar="0.1",
                ffn_num=ffn_num,
                d_model=768,
                # VPT related
                vpt_on=False,
                vpt_num=0,
            )
            if name == "pretrained_vit_b16_224_adapter":
                model = vision_transformer_adapter.vit_base_patch16_224_adapter(num_classes=0,
                    global_pool=False, drop_path_rate=0.0, tuning_config=tuning_config)
                model.out_dim=768
            elif name == "pretrained_vit_b16_224_in21k_adapter":
                model = vision_transformer_adapter.vit_base_patch16_224_in21k_adapter(num_classes=0,
                    global_pool=False, drop_path_rate=0.0, tuning_config=tuning_config)
                model.out_dim=768
            else:
                raise NotImplementedError("Unknown type {}".format(name))
            return model.eval()
        else:
            raise NotImplementedError("Inconsistent model name and model type")
    else:
        raise NotImplementedError("Unknown type {}".format(name))
    
class BaseNet(Module):
    def __init__(self, args, pretrained):
        super(BaseNet, self).__init__()

        print('This is for the BaseNet initialization.')
        self.backbone = get_backbone(args, pretrained)
        print('After BaseNet initialization.')
        self.fc = None
        self._device = args["device"][0]

        if 'resnet' in args['backbone_type']:
            self.model_type = 'cnn'
        else:
            self.model_type = 'vit'

    @property
    def feature_dim(self):
        return self.backbone.out_dim

    def extract_vector(self, x):
        if self.model_type == 'cnn':
            self.backbone(x)['features']
        else:
            return self.backbone(x)

    def execute(self, x):
        if self.model_type == 'cnn':
            x = self.backbone(x)
            out = self.fc(x['features'])
            """
            {
                'fmaps': [x_1, x_2, ..., x_n],
                'features': features
                'logits': logits
            }
            """
            out.update(x)
        else:
            x = self.backbone(x)
            out = self.fc(x)
            out.update({"features": x})

        return out

    def update_fc(self, nb_classes):
        pass

    def generate_fc(self, in_dim, out_dim):
        pass

    def copy(self):
        return copy.deepcopy(self)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
        self.eval()

        return self
    
class IncrementalNet(BaseNet):
    def __init__(self, args, pretrained, gradcam=False):
        super().__init__(args, pretrained)
        self.gradcam = gradcam
        if hasattr(self, "gradcam") and self.gradcam:
            self._gradcam_hooks = [None, None]
            self.set_gradcam_hook()

    def update_fc(self, nb_classes):
        fc = self.generate_fc(self.feature_dim, nb_classes)
        if self.fc is not None:
            nb_output = self.fc.out_features
            weight = copy.deepcopy(self.fc.weight.data)
            bias = copy.deepcopy(self.fc.bias.data)
            fc.weight.data[:nb_output] = weight
            fc.bias.data[:nb_output] = bias

        del self.fc
        self.fc = fc

    def weight_align(self, increment):
        weights = self.fc.weight.data
        newnorm = jt.norm(weights[-increment:, :], p=2, dim=1)
        oldnorm = jt.norm(weights[:-increment, :], p=2, dim=1)
        meannew = jt.mean(newnorm)
        meanold = jt.mean(oldnorm)
        gamma = meanold / meannew
        print("alignweights,gamma=", gamma)
        self.fc.weight.data[-increment:, :] *= gamma

    def generate_fc(self, in_dim, out_dim):
        fc = SimpleLinear(in_dim, out_dim)
        return fc

    def execute(self, x):
        if self.model_type == 'cnn':
            x = self.backbone(x)
            out = self.fc(x["features"])
            out.update(x)
        else:
            x = self.backbone(x)
            out = self.fc(x)
            out.update({"features": x})

        if hasattr(self, "gradcam") and self.gradcam:
            out["gradcam_gradients"] = self._gradcam_gradients
            out["gradcam_activations"] = self._gradcam_activations
        return out

    def unset_gradcam_hook(self):
        self._gradcam_hooks[0].remove()
        self._gradcam_hooks[1].remove()
        self._gradcam_hooks[0] = None
        self._gradcam_hooks[1] = None
        self._gradcam_gradients, self._gradcam_activations = [None], [None]

    def set_gradcam_hook(self):
        self._gradcam_gradients, self._gradcam_activations = [None], [None]

        def backward_hook(module, grad_input, grad_output):
            self._gradcam_gradients[0] = grad_output[0]
            return None

        def forward_hook(module, input, output):
            self._gradcam_activations[0] = output
            return None

        self._gradcam_hooks[0] = self.backbone.last_conv.register_backward_hook(
            backward_hook
        )
        self._gradcam_hooks[1] = self.backbone.last_conv.register_forward_hook(
            forward_hook
        )

class SimpleCosineIncrementalNet(BaseNet):
    def __init__(self, args, pretrained):
        super().__init__(args, pretrained)

    def update_fc(self, nb_classes, nextperiod_initialization=None):
        fc = self.generate_fc(self.feature_dim, nb_classes)
        if self.fc is not None:
            nb_output = self.fc.out_features
            weight = copy.deepcopy(self.fc.weight.data)
            fc.sigma.data = self.fc.sigma.data
            if nextperiod_initialization is not None:
                weight = jt.concat([weight, nextperiod_initialization])
            else:
                weight = jt.concat([weight, jt.zeros(nb_classes - nb_output, self.feature_dim)])
            fc.weight = nn.Parameter(weight)
        del self.fc
        self.fc = fc

    def generate_fc(self, in_dim, out_dim):
        fc = CosineLinear(in_dim, out_dim)
        return fc
    
class SimpleVitNet(BaseNet):
    def __init__(self, args, pretrained):
        super().__init__(args, pretrained)

    def update_fc(self, nb_classes, nextperiod_initialization=None):
        fc = self.generate_fc(self.feature_dim, nb_classes)
        if self.fc is not None:
            nb_output = self.fc.out_features
            weight = copy.deepcopy(self.fc.weight.data)
            fc.sigma.data = self.fc.sigma.data
            if nextperiod_initialization is not None:
                weight = jt.concat([weight, nextperiod_initialization])
            else:
                weight = jt.concat([weight, jt.zeros(nb_classes - nb_output, self.feature_dim)])
            fc.weight = nn.Parameter(weight)
        del self.fc
        self.fc = fc

    def generate_fc(self, in_dim, out_dim):
        fc = CosineLinear(in_dim, out_dim)
        return fc

    def extract_vector(self, x):
        return self.backbone(x)

    def execute(self, x):
        x = self.backbone(x)
        out = self.fc(x)
        out.update({"features": x})
        return out
    
class MultiBranchCosineIncrementalNet_adapt_AC(BaseNet):
    def __init__(self, args, pretrained):
        super().__init__(args, pretrained)

        # no need the backbone.

        print(
            'Clear the backbone in MultiBranchCosineIncrementalNet, since we are using self.backbones with dual branches')
        self.backbone = jt.nn.Identity()
        self.ac_model = None
        for param in self.backbone.parameters():
            param.requires_grad = False

        self.backbones = nn.ModuleList()
        self.args = args

        if 'resnet' in args['backbone_type']:
            self.model_type = 'cnn'
        else:
            self.model_type = 'vit'

    def update_fc(self, nb_classes, Hidden, cosine_fc = False):
        if cosine_fc:
            fc = self.generate_fc(self._feature_dim, 0, nb_classes,cosine_fc)
            if self.fc is not None:
                nb_output = self.fc.out_features
                weight = copy.deepcopy(self.fc.weight.data)
                fc.sigma.data = self.fc.sigma.data
                weight = jt.concat([weight, jt.zeros(nb_classes - nb_output, self._feature_dim)])
                fc.weight = nn.Parameter(weight)
            del self.fc
            self.fc = fc
        else:
            ac_model = self.generate_fc(self._feature_dim, Hidden, nb_classes)

            if self.ac_model is not None:
                nb_output = self.ac_model.out_features
                hidden_weight = jt.array(copy.deepcopy(self.ac_model.fc[0].weight.data))
                ac_model.fc[0].weight = nn.Parameter(hidden_weight.float())

                weight = copy.deepcopy(self.ac_model.fc[-1].weight.data)
                weight = jt.concat([weight, jt.zeros(nb_classes - nb_output, Hidden)])

                ac_model.fc[-1].weight = nn.Parameter(weight.float())

            del self.ac_model
            self.ac_model = ac_model


    def generate_fc(self, in_dim, Hidden, out_dim, cosine_fc = False):
        if cosine_fc:
            fc = CosineLinear2(in_dim, out_dim)
        else:
            fc = AC_Linear(in_dim, Hidden, out_dim)
        return fc

    def extract_vector(self, x):
        if self.model_type == 'cnn':
            features = [backbone(x)["features"] for backbone in self.backbones]
        else:
            features = [backbone(x) for backbone in self.backbones]
        return features

    def execute(self, x):
        if self.model_type == 'cnn':
            features = [backbone(x)["features"] for backbone in self.backbones]
        else:
            features = [backbone(x) for backbone in self.backbones]

        features = jt.concat(features, 1)
        # import pdb; pdb.set_trace()
        train_out = self.fc(features)
        out = self.ac_model(features)
        out.update({"features": features})
        out.update({"train_logits": train_out["train_logits"]})
        return out

    def construct_dual_branch_network(self, tuned_model):
        # if 'ssf' in self.args['backbone_type']:
        #     newargs = copy.deepcopy(self.args)
        #     newargs['backbone_type'] = newargs['backbone_type'].replace('_ssf', '')
        #     print(newargs['backbone_type'])
        #     self.backbones.append(get_backbone(newargs))  # pretrained model without scale
        # elif 'vpt' in self.args['backbone_type']:
        #     newargs = copy.deepcopy(self.args)
        #     newargs['backbone_type'] = newargs['backbone_type'].replace('_vpt', '')
        #     print(newargs['backbone_type'])
        #     self.backbones.append(get_backbone(newargs))  # pretrained model without vpt
        # elif 'adapter' in self.args['backbone_type']:
        #     newargs = copy.deepcopy(self.args)
        #     newargs['backbone_type'] = newargs['backbone_type'].replace('_adapter', '')
        #     print(newargs['backbone_type'])
        #     self.backbones.append(get_backbone(newargs))  # pretrained model without adapter
        # else:
        #     self.backbones.append(get_backbone(self.args))  # the pretrained model itself

        self.backbones.append(tuned_model.backbone)  # adappted tuned model

        self._feature_dim = self.backbones[0].out_dim * len(self.backbones)
        self.fc = self.generate_fc(self._feature_dim, 0, self.args['init_cls'], cosine_fc=True)