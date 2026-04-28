import numpy as np
import torch
import torch.nn as nn

from ss_baselines.common.utils import Flatten
from sen_baselines.enmus.models.seldnet import MultiHeadAttentionLayer
from sen_baselines.enmus.models.visual_cnn import conv_output_dim, layer_init

class AudioCRNN(nn.Module):
    def __init__(self, observation_space, output_size, audiogoal_sensor) -> None:
        super().__init__()
        self._number_input_audio = observation_space.spaces[audiogoal_sensor].shape[2]
        self._audiogoal_sensor = audiogoal_sensor

        cnn_dimensions = np.array(
            observation_space.spaces[audiogoal_sensor].shape[:2], dtype=np.int32
        )

        if cnn_dimensions[0] < 30 or cnn_dimensions[1] < 30:
            self._cnn_layers_kernel_size = [(5, 5), (3, 3), (3, 3)]
            self._cnn_layers_stride = [(2, 2), (2, 2), (1, 1)]
        else:
            self._cnn_layers_kernel_size = [(8, 8), (4, 4), (3, 3)]
            self._cnn_layers_stride = [(4, 4), (2, 2), (1, 1)]

        for kernel_size, stride in zip(
            self._cnn_layers_kernel_size, self._cnn_layers_stride
        ):
            cnn_dimensions = conv_output_dim(
                dimension=cnn_dimensions,
                padding=np.array([0, 0], dtype=np.float32),
                dilation=np.array([1, 1], dtype=np.float32),
                kernel_size=np.array(kernel_size, dtype=np.float32),
                stride=np.array(stride, dtype=np.float32),
            )
            
        self.cnn = nn.Sequential(
            nn.Conv2d(
                in_channels=self._number_input_audio,
                out_channels=32,
                kernel_size=self._cnn_layers_kernel_size[0],
                stride=self._cnn_layers_stride[0],
            ),
            nn.ReLU(True),
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=self._cnn_layers_kernel_size[1],
                stride=self._cnn_layers_stride[1],
            ),
            nn.ReLU(True),
            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=self._cnn_layers_kernel_size[2],
                stride=self._cnn_layers_stride[2],
            ),
            Flatten(),
            nn.Linear(64 * cnn_dimensions[0] * cnn_dimensions[1], output_size),
            nn.ReLU(True),
        )

        self.attn = MultiHeadAttentionLayer(
            hidden_size=output_size,
            n_heads=16,
            dropout=0.05,
        )
        self.fnn = nn.Sequential(
            nn.ReLU(True),
            nn.Linear(output_size, output_size),
            nn.ReLU(True),
        )
    
        layer_init(self.cnn)
        layer_init(self.fnn)

    def forward(self, observations):
        cnn_input = []
        audio_observations = observations[self._audiogoal_sensor]
        audio_observations = audio_observations.permute(0, 3, 1, 2)

        cnn_input.append(audio_observations)
        cnn_input = torch.cat(cnn_input, dim=1)

        x = self.cnn(cnn_input)
        x = self.attn.forward(x, x, x)

        x = x.squeeze(1)
        x = self.fnn(x)
        print("withoutGD_CRNN",x.shape)
        return x


class AudioCRNN_GD(nn.Module):
    def __init__(self, observation_space, output_size, audiogoal_sensor) -> None:
        super().__init__()
        self._number_input_audio = observation_space.spaces[audiogoal_sensor].shape[2]
        self._audiogoal_sensor = audiogoal_sensor

        cnn_dimensions = np.array([65, 25])

        if cnn_dimensions[0] < 30 or cnn_dimensions[1] < 30:
            self._cnn_layers_kernel_size = [(5, 5), (3, 3), (3, 3)]
            self._cnn_layers_stride = [(2, 2), (2, 2), (1, 1)]
        else:
            self._cnn_layers_kernel_size = [(8, 8), (4, 4), (3, 3)]
            self._cnn_layers_stride = [(4, 4), (2, 2), (1, 1)]

        for kernel_size, stride in zip(
            self._cnn_layers_kernel_size, self._cnn_layers_stride
        ):
            cnn_dimensions = conv_output_dim(
                dimension=cnn_dimensions,
                padding=np.array([0, 0], dtype=np.float32),
                dilation=np.array([1, 1], dtype=np.float32),
                kernel_size=np.array(kernel_size, dtype=np.float32),
                stride=np.array(stride, dtype=np.float32),
            )
            
        self.cnn = nn.Sequential(
            nn.Conv2d(
                in_channels=self._number_input_audio,
                out_channels=32,
                kernel_size=self._cnn_layers_kernel_size[0],
                stride=self._cnn_layers_stride[0],
            ),
            nn.ReLU(True),
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=self._cnn_layers_kernel_size[1],
                stride=self._cnn_layers_stride[1],
            ),
            nn.ReLU(True),
            nn.Conv2d(
                in_channels=64,
                out_channels=64,
                kernel_size=self._cnn_layers_kernel_size[2],
                stride=self._cnn_layers_stride[2],
            ),
            Flatten(),
            nn.Linear(64 * cnn_dimensions[0] * cnn_dimensions[1], output_size),
            nn.ReLU(True),
        )

        self.attn = MultiHeadAttentionLayer(
            hidden_size=output_size,
            n_heads=16,
            dropout=0.05,
        )
        self.fnn = nn.Sequential(
            nn.ReLU(True),
            nn.Linear(output_size, output_size),
            nn.ReLU(True),
        )
    
        layer_init(self.cnn)
        layer_init(self.fnn)

    def forward(self, observations):
        cnn_input = []
        # print("observations[self._audiogoal_sensor]",observations[self._audiogoal_sensor].shape)
        # observations[self._audiogoal_sensor]
        # torch.Size([16, 65, 126, 4])
        # observations[self._audiogoal_sensor]
        # torch.Size([1280, 65, 126, 4])

        audio_observations = observations[self._audiogoal_sensor]
        audio_observations = audio_observations.permute(0, 3, 1, 2)
        audio_observations = audio_observations[:, :, :, -25:]

        # print("audio_observations",audio_observations.shape)
        # audio_observations
        # torch.Size([16, 4, 65, 25])

        cnn_input.append(audio_observations)
        
        cnn_input = torch.cat(cnn_input, dim=1)
        # print("cnn_input",cnn_input.shape)
        # cnn_input
        # torch.Size([16, 4, 65, 25])
        # cnn_input
        # torch.Size([1280, 4, 65, 25])
        #16是指并行的环境数量，16*80步数用于ppo的梯度下降
        #对数据的解释双耳 (Binaural) + 特征：如果是双耳录音（2个通道），可能是 (左声道幅度, 左声道相位, 右声道幅度, 右声道相位) 组合成了 4 个通道。
        #它表示将声音信号分解成了 65 个不同的频率带通常是 64，这里是 65 可能是因为保留了直流分量或者特殊的 FFT 设置)
        #原始数据是 126（代表环境缓冲区里存了比较长的一段历史声音）通过代码 [:, :, :, -25:] 进行了切片


        x = self.cnn(cnn_input)
        x = self.attn.forward(x, x, x)

        x = x.squeeze(1)
        x = self.fnn(x)
        # print("withGD_CRNN", x.shape)
        # withGD_CRNN
        # torch.Size([16, 512])
        # withGD_CRNN
        # torch.Size([16, 512])
        # withGD_CRNN
        # torch.Size([1280, 512])

        return x