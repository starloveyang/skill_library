"""
  @LiuXin--2024.12.17
  数据处理函数，将网上的开源数据集进行相关处理，封装到后续的数据处理代码utils中
"""
import cv2, h5py, fnmatch, os, torch, json, datetime, logging
import numpy as np
from tqdm import tqdm

def data_process(filepath: str):
    H5py_name = []

    for root, dirs, files in os.walk(top=filepath, topdown=True):

        for filename in fnmatch.filter(files, '*.hdf5'):
            H5py_name.append(os.path.join(root, filename))

    return H5py_name


def process_file(camera_names, H5py_list: list, state_name, path_index=None):

    logging.warning(f"当前数据集是{state_name[0]}")

    all_actions, all_state, all_episode_len, all_shape, image_dict = [],[],[],[], []

    if path_index is not None:

        for item in path_index:

            f = h5py.File(H5py_list[item], "r")

            actions = np.array(f[state_name[2]])
            state = np.array(f["observations"][state_name[1]])

            camera_dict = []
            for camera_index, cam_name in enumerate(camera_names):

                camera_dict.append((state_name[0], cam_name, f['observations']['images'][cam_name]))

            assert len(camera_dict) > 0

            image_dict.append(camera_dict)

            all_actions.append(actions)
            all_state.append(state)

            all_shape.append(actions.shape)

        return all_state, all_actions, image_dict, all_shape

    else:

        for file in H5py_list:

            f = h5py.File(file, "r")

            actions = np.array(f[state_name[2]])
            state = np.array(f["observations"][state_name[1]])

            all_actions.append(torch.from_numpy(actions))
            all_state.append(torch.from_numpy(state))
            all_episode_len.append(len(state))

        return all_state, all_actions, all_episode_len

def get_norm(all_state, all_actions):

    all_state = [torch.tensor(state) if not isinstance(state, torch.Tensor) else state for state in all_state]
    all_actions = [torch.tensor(action) if not isinstance(action, torch.Tensor) else action for action in all_actions]

    all_state = torch.cat(all_state)
    all_actions = torch.cat(all_actions)

    state_mean = torch.mean(all_state, dim=0)
    state_std = torch.std(all_state, dim=0)

    action_mean = torch.mean(all_actions.float(), dim=0)
    action_std = torch.std(all_actions.float(), dim=0)

    stats = {
        "action_mean": action_mean.numpy().squeeze().tolist(),
        "action_std": action_std.numpy().squeeze().tolist(),
        "state_mean": state_mean.numpy().squeeze().tolist(),
        "state_std": state_std.numpy().squeeze().tolist(),
    }

    return stats


if __name__ == "__main__":
    pass


    
