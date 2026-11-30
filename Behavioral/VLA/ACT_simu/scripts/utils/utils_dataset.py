"""
@LiuXin-2024.08.23
  --针对 Dinov2 进行了相关的修改
  --修改如下:
     --大改了EpisodicDataset函数
     --改动了load_data函数
     --添加了parse_id 函数和find_all_ckpt函数
"""

import numpy as np
import torch, logging, IPython, warnings, json, argparse, time

from torch.utils.data import TensorDataset, DataLoader
from torchvision.transforms import v2

from utils.utils_datapro import data_process, process_file, get_norm

e = IPython.embed

warnings.filterwarnings("ignore")
transform = v2.Compose([v2.Resize((16 * 14, 22 * 14))])
normalize = v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

class EpisodicDataset(torch.utils.data.Dataset):

    def __init__(self, episode_ids, dataset_dir, norm_stats, camera_names, state_name, chunk_size = 1, feature_loss = 0.000, history_stack = 0):
        super(EpisodicDataset).__init__()

        logging.warning("Dataset init !!")

        logging.warning(f"Feature loss is {feature_loss}")

        self.episode_ids = episode_ids
        self.dataset_dir = dataset_dir
        self.norm_stats = norm_stats
        self.is_sim = False
        self.states = []
        self.actions = []
        self.image_dict = []

        self.max_pad_len = 200
        self.history_stack = history_stack
        self.original_action_shapes = []
        self.camera_names = camera_names
        self.chunk_size = chunk_size
        self.feature_loss = feature_loss

        for camera_index, (dataset_name, camera_name) in enumerate(camera_names):

            for index, (assert_name, _) in enumerate(self.dataset_dir):

                if assert_name == dataset_name:

                    all_state, all_actions, image_dict, all_shape = process_file(camera_names=camera_name, H5py_list=self.dataset_dir[index][1],
                                                              state_name = state_name[camera_index], path_index=self.episode_ids[index][1])

                    self.states.extend(all_state)
                    self.actions.extend(all_actions)
                    self.original_action_shapes.extend(all_shape)

                    self.image_dict.extend(image_dict)

        logging.warning(f"state shape is {len(self.states)}")

        logging.warning("Dataset Process success!!")

    def __len__(self):

        return len(self.original_action_shapes)

    def __getitem__(self, index):

        sample_full_episode = False
        original_action_shape = self.original_action_shapes[index]
        episode_len = original_action_shape[0]
        start_ts = np.random.choice(episode_len)

        qpos = self.states[index][start_ts]

        image_dict = dict()
        image_dict_future = dict()

        for _, cam_name, camera_dataset in self.image_dict[index]:

            image_dict[cam_name] = camera_dataset[start_ts]
            if self.feature_loss:
                dummy_index = min(start_ts + self.chunk_size, episode_len - 1)
                image_dict_future[cam_name] = camera_dataset[dummy_index]

        all_cam_images = []
        all_cam_images_future = []

        for cam_name in image_dict.keys():
            all_cam_images.append(image_dict[cam_name])

            if self.feature_loss:
                all_cam_images_future.append(image_dict_future[cam_name])

        all_cam_images = np.stack(all_cam_images, axis=0)
        image_data = torch.from_numpy(all_cam_images)

        if self.feature_loss:
            all_cam_images_future = np.stack(all_cam_images_future, axis=0)
            image_data_future = torch.from_numpy(all_cam_images_future)
            image_data = torch.cat([image_data, image_data_future], dim=0)

        image_data = torch.einsum(' k h w c -> k c h w', image_data)
        image_data = image_data / 255.0
        image = transform(normalize(image_data))

        start_ts_action = start_ts
        all_time_action_padded = np.zeros((self.max_pad_len + original_action_shape[0], original_action_shape[1]), dtype=np.float32 )
        all_time_action_padded[: episode_len] = self.actions[index][:]
        is_pad = np.zeros((self.max_pad_len + original_action_shape[0],), dtype=np.float32)
        is_pad[episode_len:] = 1
        padded_action = all_time_action_padded[start_ts_action: start_ts_action + self.max_pad_len]
        is_pad = is_pad[start_ts_action: start_ts_action + self.max_pad_len]
        qpos_data = torch.from_numpy(qpos).float()

        if self.history_stack > 0:

            last_indices = np.max(0, np.arange(start_ts_action - self.history_stack, start_ts)).astype(int)

            last_action = self.actions[index][last_indices, :]

        action_data = torch.from_numpy(padded_action).float()

        is_pad = torch.from_numpy(is_pad).bool()

        action_data = (action_data - np.asarray(self.norm_stats["action_mean"]) ) / np.asarray(self.norm_stats["action_std"])
        qpos_data = (qpos_data - np.asarray(self.norm_stats["state_mean"])) / np.asarray(self.norm_stats["state_std"])

        return image, qpos_data, action_data, is_pad

class VLADataset(object):
    """数据集提取和封装的函数，主要用于数据集的处理"""

    def __init__(self, file_path):

        self.all_eps = []

        for dataset_name, dataset_path in file_path:
            self.all_eps.append((dataset_name, data_process(filepath=dataset_path)))

        logging.info("#################################")

    def Norm(self, camera_names, state_name):

        all_state = []
        all_actions = []
        all_episode_len = []

        for camera_index, (dataset_name, camera_name) in enumerate(camera_names):

            for index, (assert_name, _) in enumerate(self.all_eps):

                if assert_name == dataset_name:
                    state, actions, episode_len = process_file(camera_names=camera_name, H5py_list=self.all_eps[index][1], state_name=state_name[camera_index])
                    all_state.extend(state)
                    all_actions.extend(actions)
                    all_episode_len.append((dataset_name, episode_len))

        stats = get_norm(all_state=all_state, all_actions=all_actions)

        return stats, all_episode_len

def load_data(camera_names, file_paths, state_name, batch_size_train, train_ratio = 0.9, feature_loss = 0.000):

    Vla = VLADataset(file_path=file_paths)

    all_eps = Vla.all_eps

    norm_stats, all_episode_len = Vla.Norm(camera_names= camera_names, state_name = state_name)

    train_indices, val_indices = [], []

    for dataset_name, episode_len in all_episode_len:

        num_episodes = len(episode_len)
        shuffled_indices = np.random.permutation(num_episodes)
        train_indices.append((dataset_name, shuffled_indices[:int(train_ratio * num_episodes)]))

        val_indices.append((dataset_name, shuffled_indices[int(train_ratio * num_episodes):]))

    train_dataset = EpisodicDataset(train_indices, dataset_dir=all_eps, norm_stats=norm_stats, camera_names=camera_names, state_name=state_name, feature_loss=feature_loss)

    val_dataset = EpisodicDataset(val_indices, dataset_dir=all_eps, norm_stats=norm_stats, camera_names=camera_names, state_name=state_name, feature_loss=feature_loss)

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size_train, shuffle=True, pin_memory=True, num_workers=1, prefetch_factor=1)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size_train, shuffle=True, pin_memory=True, num_workers=1, prefetch_factor=1)

    return train_dataloader, val_dataloader, norm_stats


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    
    parser.add_argument('--dataset_config', type=str,
                        default="/home/js/Users/LiuXin/ACT/configs/dataset.json",)

    parser.add_argument('--batch_size_train', type=int, default=1)
    parser.add_argument('--data_name', type=str, default="sim_transfer_cube_scripted")

    parser.add_argument('--batch_size_val', type=int, default=1,)
    parser.add_argument('--camera_names', type=str, default=["top"])


    args = parser.parse_args()

    load_data(args=args)



