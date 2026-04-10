import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init
import timm  # Required for Swin Transformer backbone


def init_weights(net, init_type='normal', gain=0.02):
    def init_func(m):
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:
            init.normal_(m.weight.data, 1.0, gain)
            init.constant_(m.bias.data, 0.0)

    print('initialize network with %s' % init_type)
    net.apply(init_func)


class conv_block(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(conv_block, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class up_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(up_conv, self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.up(x)
        return x


class Recurrent_block(nn.Module):
    def __init__(self, ch_out, t=2):
        super(Recurrent_block, self).__init__()
        self.t = t
        self.ch_out = ch_out
        self.conv = nn.Sequential(
            nn.Conv2d(ch_out, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        for i in range(self.t):

            if i == 0:
                x1 = self.conv(x)

            x1 = self.conv(x + x1)
        return x1


class RRCNN_block(nn.Module):
    def __init__(self, ch_in, ch_out, t=2):
        super(RRCNN_block, self).__init__()
        self.RCNN = nn.Sequential(
            Recurrent_block(ch_out, t=t),
            Recurrent_block(ch_out, t=t)
        )
        self.Conv_1x1 = nn.Conv2d(ch_in, ch_out, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.Conv_1x1(x)
        x1 = self.RCNN(x)
        return x + x1


class single_conv(nn.Module):
    def __init__(self, ch_in, ch_out):
        super(single_conv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.conv(x)
        return x


class Attention_block(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super(Attention_block, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)

        return x * psi


class U_Net(nn.Module):
    def __init__(self, img_ch=3, output_ch=1):
        super(U_Net, self).__init__()

        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Conv1 = conv_block(ch_in=img_ch, ch_out=64)
        self.Conv2 = conv_block(ch_in=64, ch_out=128)
        self.Conv3 = conv_block(ch_in=128, ch_out=256)
        self.Conv4 = conv_block(ch_in=256, ch_out=512)
        self.Conv5 = conv_block(ch_in=512, ch_out=1024)

        self.Up5 = up_conv(ch_in=1024, ch_out=512)
        self.Up_conv5 = conv_block(ch_in=1024, ch_out=512)

        self.Up4 = up_conv(ch_in=512, ch_out=256)
        self.Up_conv4 = conv_block(ch_in=512, ch_out=256)

        self.Up3 = up_conv(ch_in=256, ch_out=128)
        self.Up_conv3 = conv_block(ch_in=256, ch_out=128)

        self.Up2 = up_conv(ch_in=128, ch_out=64)
        self.Up_conv2 = conv_block(ch_in=128, ch_out=64)

        self.Conv_1x1 = nn.Conv2d(64, output_ch, kernel_size=1, stride=1, padding=0)
        self.Th = nn.Sigmoid()

    def forward(self, x):
        # encoding path
        x1 = self.Conv1(x)

        x2 = self.Maxpool(x1)
        x2 = self.Conv2(x2)

        x3 = self.Maxpool(x2)
        x3 = self.Conv3(x3)

        x4 = self.Maxpool(x3)
        x4 = self.Conv4(x4)

        x5 = self.Maxpool(x4)
        x5 = self.Conv5(x5)

        # decoding + concat path
        d5 = self.Up5(x5)
        d5 = torch.cat((x4, d5), dim=1)

        d5 = self.Up_conv5(d5)

        d4 = self.Up4(d5)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_conv3(d3)

        d2 = self.Up2(d3)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_conv2(d2)

        d1 = self.Conv_1x1(d2)
        d1 = self.Th(d1)
        return d1


class R2U_Net(nn.Module):
    def __init__(self, img_ch=3, output_ch=1, t=2):
        super(R2U_Net, self).__init__()

        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Upsample = nn.Upsample(scale_factor=2)

        self.RRCNN1 = RRCNN_block(ch_in=img_ch, ch_out=64, t=t)

        self.RRCNN2 = RRCNN_block(ch_in=64, ch_out=128, t=t)

        self.RRCNN3 = RRCNN_block(ch_in=128, ch_out=256, t=t)

        self.RRCNN4 = RRCNN_block(ch_in=256, ch_out=512, t=t)

        self.RRCNN5 = RRCNN_block(ch_in=512, ch_out=1024, t=t)

        self.Up5 = up_conv(ch_in=1024, ch_out=512)
        self.Up_RRCNN5 = RRCNN_block(ch_in=1024, ch_out=512, t=t)

        self.Up4 = up_conv(ch_in=512, ch_out=256)
        self.Up_RRCNN4 = RRCNN_block(ch_in=512, ch_out=256, t=t)

        self.Up3 = up_conv(ch_in=256, ch_out=128)
        self.Up_RRCNN3 = RRCNN_block(ch_in=256, ch_out=128, t=t)

        self.Up2 = up_conv(ch_in=128, ch_out=64)
        self.Up_RRCNN2 = RRCNN_block(ch_in=128, ch_out=64, t=t)

        self.Conv_1x1 = nn.Conv2d(64, output_ch, kernel_size=1, stride=1, padding=0)
        self.Th = nn.Sigmoid()

    def forward(self, x):
        # encoding path
        x1 = self.RRCNN1(x)

        x2 = self.Maxpool(x1)
        x2 = self.RRCNN2(x2)

        x3 = self.Maxpool(x2)
        x3 = self.RRCNN3(x3)

        x4 = self.Maxpool(x3)
        x4 = self.RRCNN4(x4)

        x5 = self.Maxpool(x4)
        x5 = self.RRCNN5(x5)

        # decoding + concat path
        d5 = self.Up5(x5)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_RRCNN5(d5)

        d4 = self.Up4(d5)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_RRCNN4(d4)

        d3 = self.Up3(d4)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_RRCNN3(d3)

        d2 = self.Up2(d3)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_RRCNN2(d2)

        d1 = self.Conv_1x1(d2)
        d1 = self.Th(d1)
        return d1


class AttU_Net(nn.Module):
    def __init__(self, img_ch=3, output_ch=1):
        super(AttU_Net, self).__init__()

        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Conv1 = conv_block(ch_in=img_ch, ch_out=64)
        self.Conv2 = conv_block(ch_in=64, ch_out=128)
        self.Conv3 = conv_block(ch_in=128, ch_out=256)
        self.Conv4 = conv_block(ch_in=256, ch_out=512)
        self.Conv5 = conv_block(ch_in=512, ch_out=1024)

        self.Up5 = up_conv(ch_in=1024, ch_out=512)
        self.Att5 = Attention_block(F_g=512, F_l=512, F_int=256)
        self.Up_conv5 = conv_block(ch_in=1024, ch_out=512)

        self.Up4 = up_conv(ch_in=512, ch_out=256)
        self.Att4 = Attention_block(F_g=256, F_l=256, F_int=128)
        self.Up_conv4 = conv_block(ch_in=512, ch_out=256)

        self.Up3 = up_conv(ch_in=256, ch_out=128)
        self.Att3 = Attention_block(F_g=128, F_l=128, F_int=64)
        self.Up_conv3 = conv_block(ch_in=256, ch_out=128)

        self.Up2 = up_conv(ch_in=128, ch_out=64)
        self.Att2 = Attention_block(F_g=64, F_l=64, F_int=32)
        self.Up_conv2 = conv_block(ch_in=128, ch_out=64)

        self.Conv_1x1 = nn.Conv2d(64, output_ch, kernel_size=1, stride=1, padding=0)

        self.Th = nn.Sigmoid()

    def forward(self, x):
        # encoding path
        x1 = self.Conv1(x)

        x2 = self.Maxpool(x1)
        x2 = self.Conv2(x2)

        x3 = self.Maxpool(x2)
        x3 = self.Conv3(x3)

        x4 = self.Maxpool(x3)
        x4 = self.Conv4(x4)

        x5 = self.Maxpool(x4)
        x5 = self.Conv5(x5)

        # decoding + concat path
        d5 = self.Up5(x5)
        x4 = self.Att5(g=d5, x=x4)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_conv5(d5)

        d4 = self.Up4(d5)
        x3 = self.Att4(g=d4, x=x3)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_conv4(d4)

        d3 = self.Up3(d4)
        x2 = self.Att3(g=d3, x=x2)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_conv3(d3)

        d2 = self.Up2(d3)
        x1 = self.Att2(g=d2, x=x1)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_conv2(d2)

        d1 = self.Conv_1x1(d2)
        d1 = self.Th(d1)
        return d1


class R2AttU_Net(nn.Module):
    def __init__(self, img_ch=3, output_ch=1, t=2):
        super(R2AttU_Net, self).__init__()

        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Upsample = nn.Upsample(scale_factor=2)

        self.RRCNN1 = RRCNN_block(ch_in=img_ch, ch_out=64, t=t)

        self.RRCNN2 = RRCNN_block(ch_in=64, ch_out=128, t=t)

        self.RRCNN3 = RRCNN_block(ch_in=128, ch_out=256, t=t)

        self.RRCNN4 = RRCNN_block(ch_in=256, ch_out=512, t=t)

        self.RRCNN5 = RRCNN_block(ch_in=512, ch_out=1024, t=t)

        self.Up5 = up_conv(ch_in=1024, ch_out=512)
        self.Att5 = Attention_block(F_g=512, F_l=512, F_int=256)
        self.Up_RRCNN5 = RRCNN_block(ch_in=1024, ch_out=512, t=t)

        self.Up4 = up_conv(ch_in=512, ch_out=256)
        self.Att4 = Attention_block(F_g=256, F_l=256, F_int=128)
        self.Up_RRCNN4 = RRCNN_block(ch_in=512, ch_out=256, t=t)

        self.Up3 = up_conv(ch_in=256, ch_out=128)
        self.Att3 = Attention_block(F_g=128, F_l=128, F_int=64)
        self.Up_RRCNN3 = RRCNN_block(ch_in=256, ch_out=128, t=t)

        self.Up2 = up_conv(ch_in=128, ch_out=64)
        self.Att2 = Attention_block(F_g=64, F_l=64, F_int=32)
        self.Up_RRCNN2 = RRCNN_block(ch_in=128, ch_out=64, t=t)

        self.Conv_1x1 = nn.Conv2d(64, output_ch, kernel_size=1, stride=1, padding=0)

        self.Th = nn.Sigmoid()

    def forward(self, x):
        # encoding path
        x1 = self.RRCNN1(x)

        x2 = self.Maxpool(x1)
        x2 = self.RRCNN2(x2)

        x3 = self.Maxpool(x2)
        x3 = self.RRCNN3(x3)

        x4 = self.Maxpool(x3)
        x4 = self.RRCNN4(x4)

        x5 = self.Maxpool(x4)
        x5 = self.RRCNN5(x5)

        # decoding + concat path
        d5 = self.Up5(x5)
        x4 = self.Att5(g=d5, x=x4)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.Up_RRCNN5(d5)

        d4 = self.Up4(d5)
        x3 = self.Att4(g=d4, x=x3)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_RRCNN4(d4)

        d3 = self.Up3(d4)
        x2 = self.Att3(g=d3, x=x2)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.Up_RRCNN3(d3)

        d2 = self.Up2(d3)
        x1 = self.Att2(g=d2, x=x1)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.Up_RRCNN2(d2)

        d1 = self.Conv_1x1(d2)
        d1 = self.Th(d1)
        return d1


# =============================================================================
# Swin Transformer based U-Net (SwinUNet)
# =============================================================================

class SwinSegmentationHead(nn.Module):
    """
    Segmentation head that processes multi-scale features from Swin Transformer.
    """
    def __init__(self, in_channels, num_classes=1):
        super().__init__()

        # Align each scale to 256 channels using 1x1 convolution
        self.fpn_layers = nn.ModuleList()
        for in_ch in in_channels:
            self.fpn_layers.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, 256, kernel_size=1),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True)
                )
            )

        # Decoder: progressively upsample and reduce channels
        self.decoder = nn.Sequential(
            # First upsampling
            nn.Conv2d(256 * len(in_channels), 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),

            # Second upsampling
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),

            # Third upsampling
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),

            # Output layer
            nn.Conv2d(64, num_classes, kernel_size=1)
        )

    def forward(self, features):
        # Process each scale
        fpn_features = []
        for i, feat in enumerate(features):
            if i < len(self.fpn_layers):
                fpn_feat = self.fpn_layers[i](feat)
                # Upsample to the size of the first (finest) scale
                if fpn_feat.shape[-2:] != features[0].shape[-2:]:
                    fpn_feat = nn.functional.interpolate(
                        fpn_feat, size=features[0].shape[-2:],
                        mode='bilinear', align_corners=True
                    )
                fpn_features.append(fpn_feat)

        # Concatenate along channel dimension
        fused = torch.cat(fpn_features, dim=1)

        # Decode
        output = self.decoder(fused)

        return output


class SwinUNet(nn.Module):
    """
    Swin Transformer based U-Net for medical image segmentation.

    Args:
        img_ch (int): Number of input image channels. Default: 3.
        output_ch (int): Number of output segmentation classes. Default: 1.
        pretrained (bool): Whether to use ImageNet pretrained weights. Default: False.
        img_size (int): Input image size (assumed square). Default: 224.
    """
    def __init__(self, img_ch=3, output_ch=1, pretrained=False, img_size=224):
        super().__init__()

        # Load Swin Transformer backbone (tiny version with window size 7, input size 224)
        self.backbone = timm.create_model(
            'swin_tiny_patch4_window7_224',
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            img_size=img_size
        )

        # Determine the output channel counts of each stage (requires a dummy forward)
        with torch.no_grad():
            dummy = torch.randn(1, img_ch, img_size, img_size)
            features = self.backbone(dummy)
            in_channels = [f.shape[1] for f in features]
            # Optional: print the extracted channel counts for verification
            # print(f"Swin backbone output channels: {in_channels}")

        # Segmentation head
        self.seg_head = SwinSegmentationHead(in_channels, output_ch)

        # Final upsampling to match input size (if needed)
        self.final_upsample = nn.Upsample(size=(img_size, img_size), mode='bilinear', align_corners=True)

    def forward(self, x):
        # Extract multi-scale features from Swin Transformer
        features = self.backbone(x)

        # Apply segmentation head
        output = self.seg_head(features)

        # Ensure output size matches input size (may be necessary for non‑square inputs)
        if output.shape[-2:] != x.shape[-2:]:
            output = self.final_upsample(output)

        return output


# =============================================================================
# ESPNet (Efficient Spatial Pyramid Network) for semantic segmentation
# =============================================================================

class ESPModule(nn.Module):
    """Efficient Spatial Pyramid (ESP) module."""
    def __init__(self, in_channels, out_channels, dilation_rates=[1, 2, 4, 8]):
        super(ESPModule, self).__init__()

        # Reduce channels
        reduce_channels = out_channels // 4
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(in_channels, reduce_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(reduce_channels),
            nn.PReLU()
        )

        # Dilated convolution pyramid
        self.dilated_convs = nn.ModuleList()
        for rate in dilation_rates:
            self.dilated_convs.append(
                nn.Sequential(
                    nn.Conv2d(reduce_channels, reduce_channels, kernel_size=3,
                              padding=rate, dilation=rate, bias=False),
                    nn.BatchNorm2d(reduce_channels),
                    nn.PReLU()
                )
            )

        # Projection layer
        self.project_conv = nn.Sequential(
            nn.Conv2d(reduce_channels * len(dilation_rates), out_channels,
                      kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        # Shortcut connection
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)

        # Reduce
        x = self.reduce_conv(x)

        # Multi‑scale dilated convolutions
        outputs = []
        for conv in self.dilated_convs:
            outputs.append(conv(x))

        # Concatenate
        x = torch.cat(outputs, dim=1)
        x = self.project_conv(x)

        # Residual connection
        return F.prelu(x + identity, torch.tensor(0.25).to(x.device))


class DownsamplerBlock(nn.Module):
    """Downsampling block (pooling + strided convolution)."""
    def __init__(self, in_channels, out_channels):
        super(DownsamplerBlock, self).__init__()

        self.conv = nn.Conv2d(in_channels, out_channels - in_channels,
                              kernel_size=3, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels - in_channels)
        self.prelu = nn.PReLU()

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        pool = self.pool(x)
        conv = self.prelu(self.bn(self.conv(x)))
        return torch.cat([pool, conv], dim=1)


class ESPNetEncoder(nn.Module):
    """ESPNet encoder."""
    def __init__(self):
        super(ESPNetEncoder, self).__init__()

        # Initial downsampling
        self.initial_block = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.PReLU()
        )

        # Downsampling blocks
        self.downsample1 = DownsamplerBlock(16, 64)
        self.downsample2 = DownsamplerBlock(64, 128)
        self.downsample3 = DownsamplerBlock(128, 256)

        # ESP modules
        self.esp1 = ESPModule(64, 64)
        self.esp2 = ESPModule(128, 128)
        self.esp3 = ESPModule(256, 256)

    def forward(self, x):
        x = self.initial_block(x)      # 112x112
        x = self.downsample1(x)        # 56x56
        x = self.esp1(x)               # 56x56
        x = self.downsample2(x)        # 28x28
        x = self.esp2(x)               # 28x28
        x = self.downsample3(x)        # 14x14
        x = self.esp3(x)               # 14x14
        return x


class ESPNet(nn.Module):
    """
    ESPNet model for semantic segmentation.

    Args:
        img_ch (int): Number of input image channels. Default: 3.
        output_ch (int): Number of output segmentation classes. Default: 1.
        target_size (int): Desired output spatial size (square). Default: 224.
    """
    def __init__(self, img_ch=3, output_ch=1, target_size=224):
        super(ESPNet, self).__init__()

        self.target_size = target_size
        self.encoder = ESPNetEncoder()

        # Classifier (1x1 conv)
        self.classifier = nn.Sequential(
            nn.Conv2d(256, output_ch, kernel_size=1, bias=False)
        )

        # Progressive upsampling to original size
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 14x14 -> 28x28
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 28x28 -> 56x56
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 56x56 -> 112x112
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),  # 112x112 -> 224x224
        )

    def forward(self, x):
        features = self.encoder(x)
        output = self.classifier(features)
        output = self.upsample(output)
        return output


class ESPNetV2Block(nn.Module):
    """EESP block used in ESPNetV2 (lightweight version)."""
    def __init__(self, in_channels, out_channels, stride=1, dilation=1):
        super(ESPNetV2Block, self).__init__()

        self.stride = stride
        hidden_dim = out_channels // 4

        # Group pointwise convolution
        self.pw_conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, groups=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.PReLU()
        )

        # Depthwise dilated convolution
        self.dw_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride,
                      padding=dilation, dilation=dilation, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.PReLU()
        )

        # Output pointwise convolution
        self.pw_out = nn.Sequential(
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        # Shortcut
        self.shortcut = nn.Sequential()
        if stride == 2:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(kernel_size=2, stride=2),
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        elif in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)

        x = self.pw_conv(x)
        x = self.dw_conv(x)
        x = self.pw_out(x)

        return F.prelu(x + identity, torch.tensor(0.25).to(x.device))


class ESPNetV2(nn.Module):
    """
    ESPNetV2 – a more lightweight version of ESPNet.

    Args:
        img_ch (int): Number of input image channels. Default: 3.
        output_ch (int): Number of output segmentation classes. Default: 1.
        target_size (int): Desired output spatial size (square). Default: 224.
    """
    def __init__(self, img_ch=3, output_ch=1, target_size=224):
        super(ESPNetV2, self).__init__()

        self.target_size = target_size

        # Initial convolution
        self.initial = nn.Sequential(
            nn.Conv2d(img_ch, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.PReLU()
        )

        # Downsampling
        self.down1 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.PReLU()
        )

        # ESPNetV2 blocks
        self.blocks = nn.Sequential(
            ESPNetV2Block(32, 64, stride=2),
            ESPNetV2Block(64, 64),
            ESPNetV2Block(64, 64),
            ESPNetV2Block(64, 128, stride=2),
            ESPNetV2Block(128, 128),
            ESPNetV2Block(128, 128),
            ESPNetV2Block(128, 256, stride=2),
            ESPNetV2Block(256, 256),
            ESPNetV2Block(256, 256),
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Conv2d(256, output_ch, kernel_size=1, bias=False)
        )

        # Upsampling back to original size
        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
        )

    def forward(self, x):
        x = self.initial(x)      # 112x112
        x = self.down1(x)        # 56x56
        x = self.blocks(x)       # 14x14
        x = self.classifier(x)   # 14x14
        x = self.upsample(x)     # 112x112 -> 224x224
        return x