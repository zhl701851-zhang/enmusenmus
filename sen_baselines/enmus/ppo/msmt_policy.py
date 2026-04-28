import abc
import logging
import itertools
import torch
import torch.nn as nn

from soundspaces.tasks.nav import PoseSensor, SpectrogramSensor, LocationBelief, CategoryBelief, Category
from ss_baselines.common.utils import CategoricalNet
from ss_baselines.savi.models.smt_cnn import SMTCNN
from sen_baselines.enmus.models.goal_descriptor import GoalDescriptor
from sen_baselines.enmus.models.msmt_state_encoder import MSMTStateEncoder
from sen_baselines.enmus.models.audio_crnn import AudioCRNN, AudioCRNN_GD
from sen.tasks.nav import PoseSensorGD, SenCategory

DUAL_GOAL_DELIMITER = ','


class Policy(nn.Module):
    #封装了神经网络骨干 (net) 以及用于输出动作的 Actor 和用于评估状态的 Critic。
    def __init__(self, net, dim_actions):
        super().__init__()
        self.net = net
        #初始化骨干网络
        self.dim_actions = dim_actions
        #定义动作分布（分类分布），根据网络输出计算每个动作的概率
        self.action_distribution = CategoricalNet(
            self.net.output_size, self.dim_actions
        )
        #根据net网络的输出和动作概率，计算动作分布
        #初始化价值头，用于估计当前状态的价值，根据的是
        self.critic = CriticHead(self.net.output_size)

    def forward(self, *x):
        raise NotImplementedError

    def act(
        self,
        observations,
        rnn_hidden_states,
        prev_actions,
        masks,
        ext_memory,
        ext_memory_masks,
        deterministic=False,
    ):
        #print("rnn1",rnn_hidden_states.shape)
        #act函数，调用net获取当前特征，rnn特征和额外特征
        features, rnn_hidden_states, ext_memory_feats = self.net(
            observations, rnn_hidden_states, prev_actions, masks, ext_memory, ext_memory_masks
        )
        # print("features", features.shape)
        # print("rnn_hidden_states",rnn_hidden_states.shape)
        # print("ext_memory_feats",ext_memory_feats.shape)
        # features
        # torch.Size([16, 256])
        # rnn_hidden_states
        # torch.Size([1, 16, 512])
        # ext_memory_feats
        # torch.Size([16, 424])

        #print("rn2",rnn_hidden_states.shape)1*16*512


        #print(features.shape)16*256
        #根据特征获得动作分布
        distribution = self.action_distribution(features)

        value = self.critic(features)

        #如果为 True（测试模式），选择概率最大的动作；如果为 False（训练模式），根据概率采样动作（探索）
        #训练的时候根据概率进行采样动作，避免失去探索性
        if deterministic:
            action = distribution.mode()
        else:
            action = distribution.sample()

        action_log_probs = distribution.log_probs(action)

        #返回动作、动作的 Log 概率（用于计算梯度）和价值估计
        return value, action, action_log_probs, rnn_hidden_states, ext_memory_feats

    def get_value(self, observations, rnn_hidden_states, prev_actions, masks, ext_memory, ext_memory_masks):
        #仅计算当前状态的价值。通常在计算“优势函数” (Advantage) 时使用，衡量当前状态比平均情况好多少
        #根据net网络，只要特征
        features, _, _ = self.net(
            observations, rnn_hidden_states, prev_actions, masks, ext_memory, ext_memory_masks
        )
        return self.critic(features)

    def evaluate_actions(
        self,
        observations,
        rnn_hidden_states,
        prev_actions,
        masks,
        action,
        ext_memory,
        ext_memory_masks,
    ):
        features, rnn_hidden_states, ext_memory_feats = self.net(
            observations, rnn_hidden_states, prev_actions,
            masks, ext_memory, ext_memory_masks
        )
        distribution = self.action_distribution(features)
        value = self.critic(features)

        action_log_probs = distribution.log_probs(action)
        distribution_entropy = distribution.entropy().mean()

        return value, action_log_probs, distribution_entropy, rnn_hidden_states, ext_memory_feats


class CriticHead(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.fc = nn.Linear(input_size, 1)
        nn.init.orthogonal_(self.fc.weight)
        nn.init.constant_(self.fc.bias, 0)

    #一个简单的全连接层（Linear Layer），将高维特征向量压缩为 1 个数值（Scalar），代表“当前局面的评分”。
    def forward(self, x):
        return self.fc(x)


class AudioNavMSMTPolicy(Policy):

    #AudioNavMSMTPolicy: 使用标准网络 AudioNavMSMTNet。AudioNavMSMTPolicyWithGD: 使用带有目标描述符的网络 AudioNavMSMTNetWithGD
    def __init__(self, observation_space, action_space, hidden_size=128, **kwargs):
        super().__init__(
            AudioNavMSMTNet(
                observation_space,
                action_space,
                hidden_size=hidden_size,
                **kwargs
            ),
            action_space.n
        )

# Goal Descriptor (GD)声音事件描述符
class AudioNavMSMTPolicyWithGD(Policy):
    def __init__(self, observation_space, action_space, hidden_size=128, **kwargs):
        super().__init__(
            AudioNavMSMTNetWithGD(
                observation_space,
                action_space,
                hidden_size=hidden_size,
                **kwargs
            ),
            action_space.n
        )


class Net(nn.Module, metaclass=abc.ABCMeta):
    @abc.abstractmethod
    def forward(self, observations, rnn_hidden_states, prev_actions, masks):
        pass

    @property
    @abc.abstractmethod
    def output_size(self):
        pass

    @property
    @abc.abstractmethod
    def num_recurrent_layers(self):
        pass

    @property
    @abc.abstractmethod
    def is_blind(self):
        pass


class AudioNavMSMTNet(Net):
    def __init__(
        self,
        observation_space,
        action_space,
        hidden_size=128,
        use_pretrained=False,
        audio_pretrained_path='',
        visual_pretrained_path='',
        use_belief_as_goal=False,
        use_label_belief=False,
        use_location_belief=False,
        use_belief_encoding=False,
        normalize_category_distribution=False,
        use_category_input=False,
        **kwargs
    ):
        super().__init__()
        self._use_action_encoding = True
        self._use_residual_connection = False
        self._use_belief_as_goal = use_belief_as_goal
        self._use_label_belief = use_label_belief
        self._use_location_belief = use_location_belief
        self._hidden_size = hidden_size
        self._action_size = action_space.n
        self._use_belief_encoder = use_belief_encoding
        self._normalize_category_distribution = normalize_category_distribution
        self._use_category_input = use_category_input

        #处理声音频谱图 (Spectrogram)，提取听觉特征。
        assert SpectrogramSensor.cls_uuid in observation_space.spaces
        self.goal_encoder = AudioCRNN(observation_space, 512, 'spectrogram')
        self.downsample = nn.Linear(512, 128)
        audio_feature_dims = 128

        #处理 RGB 和深度图像 (Depth)，提取视觉特征
        self.visual_encoder = SMTCNN(observation_space)
        #将上一步的离散动作映射为向量（Embedding）
        if self._use_action_encoding:
            self.action_encoder = nn.Linear(self._action_size, 16)
            action_encoding_dims = 16
        else:
            action_encoding_dims = 0

        nfeats = self.visual_encoder.feature_dims + action_encoding_dims + audio_feature_dims

        if self._use_category_input:
            nfeats += 20

        # Add pose observations to the memory
        assert PoseSensor.cls_uuid in observation_space.spaces
        if PoseSensor.cls_uuid in observation_space.spaces:
            pose_dims = observation_space.spaces[PoseSensor.cls_uuid].shape[0]
            # Specify which part of the memory corresponds to pose_dims
            pose_indices = (nfeats, nfeats + pose_dims)
            nfeats += pose_dims
        else:
            pose_indices = None

        self._feature_size = nfeats

        #实例化 MSMT (Multi-Sensory Memory Transformer)。这是一个 Transformer 模块，用于处理当前观测与历史记忆 (ext_memory) 之间的关系
        self.smt_state_encoder = MSMTStateEncoder(
            nfeats,
            dim_feedforward=hidden_size,
            pose_indices=pose_indices,
            **kwargs
        )


        if self._use_belief_encoder:
            self.belief_encoder = nn.Linear(self._hidden_size, self._hidden_size)

        #如果开启，会调用 pretrained_initialization 加载预训练权重
        if use_pretrained:
            print("use_pretrained1111111111111111111111111")
            assert(audio_pretrained_path != '' and visual_pretrained_path != '')
            self.pretrained_initialization(audio_pretrained_path, visual_pretrained_path)

        self.train()

    @property
    def memory_dim(self):
        return self._feature_size

    @property
    def output_size(self):
        size = self.smt_state_encoder.hidden_state_size
        if self._use_residual_connection:
            size += self._feature_size
        return size

    @property
    def is_blind(self):
        return False

    @property
    def num_recurrent_layers(self):
        return -1

    #前项传播
    def forward(self, observations, rnn_hidden_states, prev_actions, masks, ext_memory, ext_memory_masks):
        x = self.get_features(observations, prev_actions)

        #拿到当前帧的融合特征

        #: 如果启用了 use_belief_as_goal，网络会根据当前的观测猜测目标的类别或位置，并将其作为 Transformer 的 Query (Goal)
        if self._use_belief_as_goal:
            belief = torch.zeros((x.shape[0], self._hidden_size), device=x.device)
            if self._use_label_belief:
                if self._normalize_category_distribution:
                    belief[:, :20] = nn.functional.softmax(observations[CategoryBelief.cls_uuid], dim=1)
                else:
                    belief[:, :20] = observations[CategoryBelief.cls_uuid]

            if self._use_location_belief:
                belief[:, 20:22] = observations[LocationBelief.cls_uuid]

            if self._use_belief_encoder:
                belief = self.belief_encoder(belief)
        else:
            belief = None

        #返回处理后的特征 x_att（用于决策）和原始特征 x（用于存入记忆）
        x_att = self.smt_state_encoder(x, ext_memory, ext_memory_masks, goal=belief)
        #内部是一个 Transformer Decoder 或 Attention 结构。我的目标是 belief，当前的景象 x 和我过去的记忆 ext_memory 中哪些部分最相关
        if self._use_residual_connection:
            x_att = torch.cat([x_att, x], 1)

        #x_att用于决策，rnn用于循环神经网络接口兼容性，x表示更新记忆
        return x_att, rnn_hidden_states, x

    def _get_one_hot(self, actions):
        if actions.shape[1] == self._action_size:
            return actions
        else:
            N = actions.shape[0]
            actions_oh = torch.zeros(N, self._action_size, device=actions.device)
            actions_oh.scatter_(1, actions.long(), 1)
            return actions_oh


    #从磁盘加载预训练好的 PyTorch 模型权重 (.pth 文件)。
    def pretrained_initialization(self, audio_path, visual_path):
        print("Loading pretrained models...")
        audio_state_dict = torch.load(audio_path)['state_dict']
        visual_state_dict = torch.load(visual_path)['state_dict']

        prefix_audio = 'actor_critic.net.audio_encoder.'

        audio_params = {
            k[len(prefix_audio):]: v for k, v in audio_state_dict.items()
            if prefix_audio in k
        }
        print(f"Loaded {len(audio_params)} keys for Audio Encoder")
        if len(audio_params) == 0:
            print("!!! WARNING: Audio params empty! Check prefix match.")

        self.goal_encoder.load_state_dict(audio_params, strict=False)

        # 2. 加载 Visual RGB Encoder
        prefix_rgb = 'actor_critic.net.visual_encoder.rgb_encoder.'

        rgb_params = {
            k[len(prefix_rgb):]: v for k, v in visual_state_dict.items()
            if prefix_rgb in k
        }
        print(f"Loaded {len(rgb_params)} keys for RGB Encoder")
        self.visual_encoder.rgb_encoder.load_state_dict(rgb_params, strict=False)

        # 3. 加载 Visual Depth Encoder
        prefix_depth = 'actor_critic.net.visual_encoder.depth_encoder.'

        depth_params = {
            k[len(prefix_depth):]: v for k, v in visual_state_dict.items()
            if prefix_depth in k
        }
        print(f"Loaded {len(depth_params)} keys for Depth Encoder")
        self.visual_encoder.depth_encoder.load_state_dict(depth_params, strict=False)

        # self.goal_encoder.load_state_dict(
        #     {
        #         k[len('actor_critic.net.audio_encoder.'):]: v for k, v in audio_state_dict.items()
        #         if 'actor_critic.net.audio_encoder.' in k
        #     },
        # )
        # self.visual_encoder.rgb_encoder.load_state_dict(
        #     {
        #         k[len('actor_critic.net.visual_encoder.rgb_encoder.'):]: v for k, v in visual_state_dict.items()
        #         if 'actor_critic.net.visual_encoder.rgb_encoder.' in k
        #     }
        # )
        # self.visual_encoder.depth_encoder.load_state_dict(
        #     {
        #         k[len('actor_critic.net.visual_encoder.depth_encoder.'):]: v for k, v in visual_state_dict.items()
        #         if 'actor_critic.net.visual_encoder.depth_encoder.' in k
        #     }
        # )


    def freeze_encoders(self):
        """Freeze goal, visual and fusion encoders. Pose encoder is not frozen."""
        logging.info(f'AudioNavSMCNet ===> Freezing goal, visual, fusion encoders!')
        params_to_freeze = []
        params_to_freeze.append(self.goal_encoder.parameters())
        params_to_freeze.append(self.visual_encoder.parameters())
        # if self._use_action_encoding:
        #     params_to_freeze.append(self.action_encoder.parameters())
        for p in itertools.chain(*params_to_freeze):
            p.requires_grad = False

    def set_eval_encoders(self):
        """Sets the goal, visual and fusion encoders to eval mode."""
        self.goal_encoder.eval()
        self.visual_encoder.eval()

    #observations（图像、声音频谱、姿态等）
    def get_features(self, observations, prev_actions):
        x = []
        x.append(self.visual_encoder(observations))
        x.append(self.action_encoder(self._get_one_hot(prev_actions)))
        x.append(self.downsample(self.goal_encoder(observations)))
        if self._use_category_input:
            x.append(observations[SenCategory.cls_uuid])

        x.append(observations[PoseSensor.cls_uuid])

        x = torch.cat(x, dim=1)
        print("withoutGD",x.shape)

        return x
    

class AudioNavMSMTNetWithGD(Net):
    def __init__(
        self,
        observation_space,
        action_space,
        hidden_size=128,
        use_pretrained=False,
        audio_pretrained_path='',
        visual_pretrained_path='',
        seld_pretrained_path='',
        use_belief_as_goal=False,
        use_label_belief=False,
        use_location_belief=False,
        use_belief_encoding=False,
        normalize_category_distribution=False,
        use_category_input=False,
        use_goal_descriptor=False,
        num_classes=20,
        gd_encoder_type='CRNN',
        use_downsample=True,
        **kwargs
    ):
        super().__init__()
        self._use_action_encoding = True
        self._use_residual_connection = False
        self._use_belief_as_goal = use_belief_as_goal
        self._use_label_belief = use_label_belief
        self._use_location_belief = use_location_belief
        self._hidden_size = hidden_size
        self._action_size = action_space.n
        self._use_belief_encoder = use_belief_encoding
        self._normalize_category_distribution = normalize_category_distribution
        self._use_category_input = use_category_input
        self._use_goal_descriptor = use_goal_descriptor
        self._num_classes = num_classes

        assert SpectrogramSensor.cls_uuid in observation_space.spaces
        self.goal_encoder = AudioCRNN_GD(observation_space, 512, 'spectrogram')
        self.downsample = nn.Linear(512, 128)
        audio_feature_dims = 128

        self.visual_encoder = SMTCNN(observation_space)
        if self._use_action_encoding:
            self.action_encoder = nn.Linear(self._action_size, 16)
            action_encoding_dims = 16
        else:
            action_encoding_dims = 0
        nfeats = self.visual_encoder.feature_dims + action_encoding_dims + audio_feature_dims

        if self._use_category_input:
            nfeats += 20

        assert PoseSensor.cls_uuid in observation_space.spaces
        if PoseSensor.cls_uuid in observation_space.spaces:
            pose_dims = observation_space.spaces[PoseSensor.cls_uuid].shape[0]
            # Specify which part of the memory corresponds to pose_dims
            if self._use_goal_descriptor:
                nfeats += 128
            pose_indices = (nfeats, nfeats + pose_dims)
            nfeats += pose_dims
        else:
            pose_indices = None

        if self._use_goal_descriptor:
            self.goal_descriptor = GoalDescriptor(
                observation_space,
                256,
                'spectrogram',
                PoseSensorGD.cls_uuid,
                self._num_classes,
                encoder_type=gd_encoder_type,
                downsample=use_downsample,
            )
            self.goal_downsample = nn.Linear(256, 128)

        self._feature_size = nfeats
        # print(self._feature_size)

        self.smt_state_encoder = MSMTStateEncoder(
            nfeats,
            dim_feedforward=hidden_size,
            pose_indices=pose_indices,
            **kwargs
        )

        if self._use_belief_encoder:
            self.belief_encoder = nn.Linear(self._hidden_size, self._hidden_size)

        if use_pretrained:
            print("use_pretrained111111111111111111111")
            assert(audio_pretrained_path != '' and visual_pretrained_path != '')
            self.pretrained_initialization(audio_pretrained_path, visual_pretrained_path)
            if self._use_goal_descriptor:
                assert(seld_pretrained_path != '')
                self.goal_descriptor.load_cst_parameters(seld_pretrained_path)

        self.train()

    @property
    def memory_dim(self):
        return self._feature_size

    @property
    def output_size(self):
        size = self.smt_state_encoder.hidden_state_size
        if self._use_residual_connection:
            size += self._feature_size
        return size
    
    @property
    def is_blind(self):
        return False

    @property
    def num_recurrent_layers(self):
        return -1
    
    def _get_one_hot(self, actions):
        if actions.shape[1] == self._action_size:
            return actions
        else:
            N = actions.shape[0]
            actions_oh = torch.zeros(N, self._action_size, device=actions.device)
            actions_oh.scatter_(1, actions.long(), 1)
            return actions_oh

    def pretrained_initialization(self, audio_path, visual_path):
        print("Loading pretrained models...")
        audio_state_dict = torch.load(audio_path)['state_dict']
        visual_state_dict = torch.load(visual_path)['state_dict']

        prefix_audio = 'actor_critic.net.audio_encoder.'

        audio_params = {
            k[len(prefix_audio):]: v for k, v in audio_state_dict.items()
            if prefix_audio in k
        }
        print(f"Loaded {len(audio_params)} keys for Audio Encoder")
        if len(audio_params) == 0:
            print("!!! WARNING: Audio params empty! Check prefix match.")

        self.goal_encoder.load_state_dict(audio_params, strict=False)

        # 2. 加载 Visual RGB Encoder
        prefix_rgb = 'actor_critic.net.visual_encoder.rgb_encoder.'

        rgb_params = {
            k[len(prefix_rgb):]: v for k, v in visual_state_dict.items()
            if prefix_rgb in k
        }
        print(f"Loaded {len(rgb_params)} keys for RGB Encoder")
        self.visual_encoder.rgb_encoder.load_state_dict(rgb_params, strict=False)

        # 3. 加载 Visual Depth Encoder
        prefix_depth = 'actor_critic.net.visual_encoder.depth_encoder.'

        depth_params = {
            k[len(prefix_depth):]: v for k, v in visual_state_dict.items()
            if prefix_depth in k
        }
        print(f"Loaded {len(depth_params)} keys for Depth Encoder")
        self.visual_encoder.depth_encoder.load_state_dict(depth_params, strict=False)

        # self.goal_encoder.load_state_dict(
        #     {
        #         k[len('actor_critic.net.audio_encoder.'):]: v for k, v in audio_state_dict.items()
        #         if 'actor_critic.net.audio_encoder.' in k
        #     },
        # )
        # self.visual_encoder.rgb_encoder.load_state_dict(
        #     {
        #         k[len('actor_critic.net.visual_encoder.rgb_encoder.'):]: v for k, v in visual_state_dict.items()
        #         if 'actor_critic.net.visual_encoder.rgb_encoder.' in k
        #     }
        # )
        # self.visual_encoder.depth_encoder.load_state_dict(
        #     {
        #         k[len('actor_critic.net.visual_encoder.depth_encoder.'):]: v for k, v in visual_state_dict.items()
        #         if 'actor_critic.net.visual_encoder.depth_encoder.' in k
        #     }
        # )

    def freeze_encoders(self):
        """Freeze goal, visual and fusion encoders. Pose encoder is not frozen."""
        logging.info(f'AudioNavSMCNet ===> Freezing goal, visual, fusion encoders!')
        # raise RuntimeError("正在调用 freeze_encoders！程序中断！")  # 添加这一行
        # print("Loading freeze_encoders ...")
        params_to_freeze = []
        params_to_freeze.append(self.goal_encoder.parameters())
        params_to_freeze.append(self.visual_encoder.parameters())
        # if self._use_action_encoding:
        #     params_to_freeze.append(self.action_encoder.parameters())
        if self._use_goal_descriptor:
            params_to_freeze.append(self.goal_descriptor.cst_former.parameters())
        for p in itertools.chain(*params_to_freeze):
            p.requires_grad = False

    def set_eval_encoders(self):
        """Sets the goal, visual and fusion encoders to eval mode."""
        self.goal_encoder.eval()
        self.visual_encoder.eval()
        if self._use_goal_descriptor:
            self.goal_descriptor.cst_former.eval()



    def get_features(self, observations, prev_actions):
        x = []
        visual_feat=self.visual_encoder(observations)
        x.append(visual_feat)
        # print("visual_encoder",self.visual_encoder(observations).shape)
        x.append(self.action_encoder(self._get_one_hot(prev_actions)))
        # print("action_encoder", self.action_encoder(self._get_one_hot(prev_actions)).shape)

        x.append(self.downsample(self.goal_encoder(observations)))

        # print("goalencoder", self.goal_encoder(observations).shape)
        #print("self.downsample(self.goal_encoder(observations))", self.downsample(self.goal_encoder(observations)).shape)
        # visual_encoder
        # torch.Size([16, 128])
        # action_encoder
        # torch.Size([16, 16])
        # goalencoder
        # torch.Size([16, 512])
        # visual_encoder
        # torch.Size([1280, 128])
        # action_encoder
        # torch.Size([1280, 16])
        # goalencoder
        # torch.Size([1280, 512])
        #self.downsample(self.goal_encoder(observations))128声音

        # print("self._use_category_input",self._use_category_input)True
        #print("observations[SenCategory.cls_uuid]",observations[SenCategory.cls_uuid].shape)16,20
        # 检查类别输入是否有效
        if self._use_category_input:
            # 1. 将类别特征从列表/其他类型转换为张量
            cat_feat = torch.as_tensor(observations[SenCategory.cls_uuid])
            # 2. 确保张量在正确的设备上（与其他特征保持一致）
            cat_feat = cat_feat.to(device=x[0].device, dtype=x[0].dtype)
            # 3. 检查是否为空（元素数量为0）
            if cat_feat.numel() == 0:
                # 创建与batch大小匹配的零向量（假设类别特征维度为20）
                cat_feat = torch.zeros(
                    x[0].shape[0], 20,
                    device=x[0].device,
                    dtype=x[0].dtype
                )
            x.append(cat_feat)

        if self._use_goal_descriptor:
            x.append(self.goal_downsample(self.goal_descriptor(observations)))

        # 检查姿态数据有效性
        pose_feat = observations[PoseSensor.cls_uuid]
        # 确保姿态数据至少有3个维度 (x, y, heading)
        if pose_feat.shape[1] < 3:
            # 补全缺失的维度
            missing = 3 - pose_feat.shape[1]
            pose_feat = torch.cat([
                pose_feat,
                torch.zeros(pose_feat.shape[0], missing, device=pose_feat.device)
            ], dim=1)
        x.append(pose_feat)

        # # 处理类别输入（关键修改：从现有张量获取设备）
        # if self._use_category_input:
        #     cat_obs = observations[SenCategory.cls_uuid]
        #     if isinstance(cat_obs, list):
        #         # 从视觉特征获取设备
        #         cat_tensor = torch.as_tensor(cat_obs, device=visual_feat.device)
        #     else:
        #         # 确保设备一致
        #         cat_tensor = cat_obs.to(visual_feat.device) if not isinstance(cat_obs, torch.Tensor) else cat_obs
        #     x.append(cat_tensor)
        #
        #
        # if self._use_goal_descriptor:
        #     x.append(self.goal_downsample(self.goal_descriptor(observations)))
        # x.append(observations[PoseSensor.cls_uuid])

        # print("DEBUG: x list length =", len(x))
        # for i, feat in enumerate(x):
        #     print(f"  x[{i}] type = {type(feat)}, shape = {feat.shape if isinstance(feat, torch.Tensor) else 'N/A'}")

        # print("goaldescriptor",self.goal_downsample(self.goal_descriptor(observations)).shape)
        # print("observations[PoseSensor.cls_uuid]",observations[PoseSensor.cls_uuid].shape)
        # goaldescriptor
        # torch.Size([16, 128])
        # observations[PoseSensor.cls_uuid]
        # torch.Size([16, 4])

        x = torch.cat(x, dim=1)
        #print("withGD",x.shape)
        #大多数torch.Size([16, 424])
        #torch.Size([1280, 424])


        return x

    def forward(
            self,
            observations,
            rnn_hidden_states, 
            prev_actions,
            masks,
            ext_memory,
            ext_memory_masks,
    ):
        # print(self._use_goal_descriptor)True
        x = self.get_features(observations, prev_actions)

        if self._use_belief_as_goal:
            belief = torch.zeros((x.shape[0], self._hidden_size), device=x.device)
            if self._use_label_belief:
                if self._normalize_category_distribution:
                    belief[:, :20] = nn.functional.softmax(observations[CategoryBelief.cls_uuid], dim=1)
                else:
                    belief[:, :20] = observations[CategoryBelief.cls_uuid]

            if self._use_location_belief:
                belief[:, 20:22] = observations[LocationBelief.cls_uuid]

            if self._use_belief_encoder:
                belief = self.belief_encoder(belief)
        else:
            belief = None

        x_att = self.smt_state_encoder(x, ext_memory, ext_memory_masks, goal=belief)
        if self._use_residual_connection:
            x_att = torch.cat([x_att, x], 1)


        #print(x_att.shape)16,256
        return x_att, rnn_hidden_states, x